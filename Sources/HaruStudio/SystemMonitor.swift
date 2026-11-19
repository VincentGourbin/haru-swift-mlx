// SystemMonitor.swift - what the Mac is doing while Haru talks: CPU, GPU, Neural Engine, memory, once a second
// Copyright 2026 Vincent Gourbin
//
// No administrator rights needed:
// - CPU: processor ticks of all cores (host_processor_info) and this process's CPU time (getrusage).
// - GPU: the "Device Utilization %" the IOAccelerator driver publishes, and the GPU energy counter of
//   IOReport ("Energy Model" group, libIOReport, private but stable, what macmon and others read).
// - Neural Engine: its interrupt rate (IOReport "Interrupt Statistics", ane0). Measured on an M3 Max with
//   macOS 27: 0/s at rest, about 1000/s under a Vision workload. The ANE and CPU energy channels read 0
//   on this system, so the interrupt rate is the activity signal.
// - Memory: this process's footprint, MLX's active and cached buffers, and the memory used on the Mac.

import Darwin
import Foundation
import IOKit
import HaruCore
import MLX

struct SystemSample: Sendable {
    /// All cores, 0...100.
    var cpu: Double = 0
    /// This process, in % of one core (as Activity Monitor: above 100 with several cores busy).
    var processCPU: Double = 0
    /// 0...100, nil if the driver does not publish it.
    var gpu: Double?
    /// Watts, nil without IOReport.
    var gpuWatts: Double?
    /// Neural Engine interrupts per second, nil without IOReport.
    var aneRate: Double?
    var footprint: UInt64 = 0
    var mlxActive: Int = 0
    var mlxCache: Int = 0
    var systemUsed: UInt64 = 0
    var systemTotal: UInt64 = ProcessInfo.processInfo.physicalMemory
}

final class SystemMonitor: @unchecked Sendable {
    private let queue = DispatchQueue(label: "haru.studio.monitor", qos: .utility)
    private var timer: DispatchSourceTimer?
    private var ticks: [UInt32]?
    private var processTime: Double?
    private var last = Date()
    private let report = IOReportReader()

    /// Starts sampling; `onSample` runs on the main actor.
    func start(every seconds: Double = 1, onSample: @escaping @MainActor (SystemSample) -> Void) {
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now(), repeating: seconds, leeway: .milliseconds(100))
        timer.setEventHandler { [weak self] in
            guard let self else { return }
            let sample = self.sample()
            Task { @MainActor in onSample(sample) }
        }
        self.timer = timer
        timer.resume()
    }

    func stop() { timer?.cancel(); timer = nil }

    private func sample() -> SystemSample {
        let now = Date()
        let elapsed = max(0.001, now.timeIntervalSince(last))
        last = now
        var s = SystemSample()
        s.cpu = cpuLoad()
        var usage = rusage()
        getrusage(RUSAGE_SELF, &usage)
        let time = Double(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) + Double(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1e6
        if let processTime { s.processCPU = 100 * (time - processTime) / elapsed }
        processTime = time
        s.gpu = Self.gpuUtilization()
        if let delta = report?.delta() {
            s.gpuWatts = delta.gpuJoules / elapsed
            s.aneRate = Double(delta.aneInterrupts) / elapsed
        }
        s.footprint = ProcessMemory.footprint().current
        s.mlxActive = Memory.activeMemory
        s.mlxCache = Memory.cacheMemory
        s.systemUsed = Self.systemMemoryUsed()
        return s
    }

    /// Busy share of all cores since the last call (user + system + nice ticks).
    private func cpuLoad() -> Double {
        var count: natural_t = 0
        var info: processor_info_array_t?
        var infoCount: mach_msg_type_number_t = 0
        guard host_processor_info(mach_host_self(), PROCESSOR_CPU_LOAD_INFO, &count, &info, &infoCount) == KERN_SUCCESS,
              let info else { return 0 }
        defer { vm_deallocate(mach_task_self_, vm_address_t(bitPattern: info), vm_size_t(infoCount) * vm_size_t(MemoryLayout<integer_t>.stride)) }
        let now = (0 ..< Int(infoCount)).map { UInt32(bitPattern: info[$0]) }
        defer { ticks = now }
        guard let before = ticks, before.count == now.count else { return 0 }
        var busy = 0.0, total = 0.0
        for cpu in 0 ..< Int(count) {
            let base = cpu * Int(CPU_STATE_MAX)
            func d(_ state: Int32) -> Double { Double(now[base + Int(state)] &- before[base + Int(state)]) }
            let b = d(CPU_STATE_USER) + d(CPU_STATE_SYSTEM) + d(CPU_STATE_NICE)
            busy += b
            total += b + d(CPU_STATE_IDLE)
        }
        return total > 0 ? 100 * busy / total : 0
    }

    private static func gpuUtilization() -> Double? {
        var iterator: io_iterator_t = 0
        guard IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOAccelerator"), &iterator) == KERN_SUCCESS else { return nil }
        defer { IOObjectRelease(iterator) }
        var entry = IOIteratorNext(iterator)
        while entry != 0 {
            defer { IOObjectRelease(entry); entry = IOIteratorNext(iterator) }
            if let stats = IORegistryEntryCreateCFProperty(entry, "PerformanceStatistics" as CFString, kCFAllocatorDefault, 0)?
                .takeRetainedValue() as? [String: Any], let value = stats["Device Utilization %"] as? NSNumber {
                return value.doubleValue
            }
        }
        return nil
    }

    /// Active, wired and compressed pages: what Activity Monitor calls "Memory Used", roughly.
    private static func systemMemoryUsed() -> UInt64 {
        var stats = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size)
        let status = withUnsafeMutablePointer(to: &stats) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count) }
        }
        guard status == KERN_SUCCESS else { return 0 }
        let pages = UInt64(stats.active_count) + UInt64(stats.wire_count) + UInt64(stats.compressor_page_count)
        return pages * UInt64(getpagesize())
    }
}

/// The few IOReport counters the monitor reads, through libIOReport (loaded at run time: absent, the
/// monitor shows CPU and memory only).
private final class IOReportReader {
    private typealias CopyChannels = @convention(c) (CFString?, CFString?, UInt64, UInt64, UInt64) -> Unmanaged<CFMutableDictionary>?
    private typealias Merge = @convention(c) (CFMutableDictionary, CFMutableDictionary, CFTypeRef?) -> Void
    private typealias CreateSubscription = @convention(c) (UnsafeMutableRawPointer?, CFMutableDictionary,
                                                           UnsafeMutablePointer<Unmanaged<CFMutableDictionary>?>, UInt64, CFTypeRef?) -> OpaquePointer?
    private typealias CreateSamples = @convention(c) (OpaquePointer, CFMutableDictionary?, CFTypeRef?) -> Unmanaged<CFDictionary>?
    private typealias Delta = @convention(c) (CFDictionary, CFDictionary, CFTypeRef?) -> Unmanaged<CFDictionary>?
    private typealias StringOf = @convention(c) (CFDictionary) -> Unmanaged<CFString>?
    private typealias Integer = @convention(c) (CFDictionary, UnsafeMutablePointer<Int32>?) -> Int64
    private typealias Format = @convention(c) (CFDictionary) -> UInt8

    private let samples: CreateSamples, difference: Delta, name: StringOf, subgroup: StringOf, unit: StringOf
    private let integer: Integer, format: Format
    private let subscription: OpaquePointer
    private let channels: CFMutableDictionary
    private var previous: CFDictionary?

    init?() {
        guard let lib = dlopen("/usr/lib/libIOReport.dylib", RTLD_NOW) else { return nil }
        func load<T>(_ symbol: String) -> T? { dlsym(lib, symbol).map { unsafeBitCast($0, to: T.self) } }
        guard let copy: CopyChannels = load("IOReportCopyChannelsInGroup"), let merge: Merge = load("IOReportMergeChannels"),
              let subscribe: CreateSubscription = load("IOReportCreateSubscription"),
              let samples: CreateSamples = load("IOReportCreateSamples"), let delta: Delta = load("IOReportCreateSamplesDelta"),
              let name: StringOf = load("IOReportChannelGetChannelName"), let subgroup: StringOf = load("IOReportChannelGetSubGroup"),
              let unit: StringOf = load("IOReportChannelGetUnitLabel"), let integer: Integer = load("IOReportSimpleGetIntegerValue"),
              let format: Format = load("IOReportChannelGetFormat"),
              let energy = copy("Energy Model" as CFString, nil, 0, 0, 0)?.takeRetainedValue() else { return nil }
        if let interrupts = copy("Interrupt Statistics (by index)" as CFString, nil, 0, 0, 0)?.takeRetainedValue() {
            merge(energy, interrupts, nil)
        }
        var subscribed: Unmanaged<CFMutableDictionary>?
        guard let subscription = subscribe(nil, energy, &subscribed, 0, nil), let subscribed else { return nil }
        self.samples = samples; self.difference = delta; self.name = name; self.subgroup = subgroup; self.unit = unit
        self.integer = integer; self.format = format
        self.subscription = subscription
        channels = subscribed.takeRetainedValue()
    }

    /// GPU energy (J) and Neural Engine interrupts since the last call (nil on the first one).
    func delta() -> (gpuJoules: Double, aneInterrupts: Int64)? {
        guard let now = samples(subscription, channels, nil)?.takeRetainedValue() else { return nil }
        defer { previous = now }
        guard let previous, let d = difference(previous, now, nil)?.takeRetainedValue() as NSDictionary?,
              let list = d["IOReportChannels"] as? [NSDictionary] else { return nil }
        var joules = 0.0, interrupts: Int64 = 0
        for channel in list {
            let c = channel as CFDictionary
            guard format(c) == 1, let channelName = (name(c)?.takeUnretainedValue() as String?)?.trimmingCharacters(in: .whitespaces) else { continue }
            if channelName == "GPU Energy" {
                let scale: Double = switch unit(c)?.takeUnretainedValue() as String? ?? "" {
                case "mJ": 1e-3
                case "uJ", "µJ": 1e-6
                default: 1e-9
                }
                joules += Double(integer(c, nil)) * scale
            } else if channelName.hasPrefix("First Level Interrupt Handler Count"),
                      (subgroup(c)?.takeUnretainedValue() as String?)?.hasPrefix("ane") == true {
                interrupts += integer(c, nil)
            }
        }
        return (joules, interrupts)
    }
}
