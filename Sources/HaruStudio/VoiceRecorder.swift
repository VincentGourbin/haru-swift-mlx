// VoiceRecorder.swift - record a reference voice in Haru Studio, reading a short script with acting cues
// Copyright 2026 Vincent Gourbin
//
// Haru reads its reference clip as speech it has just said itself (upstream prompt.py: the reference sits on
// the model channel, text PAD, EOP at the end), so it carries on in that clip's voice AND manner. A read
// paragraph gives a reading Haru; a lively, phone-like take with hesitations, laughs and "mm-hm"s gives
// a lively one. The script below asks for exactly that. The recording stays on this Mac (Application Support).

import AVFoundation
import SwiftUI

enum VoiceScript {
    /// (cue, line) pairs: the cue says how to say the line.
    static func lines(language: String) -> [(String, String)] {
        if language == "fr" {
            return [
                ("Naturel, comme au téléphone avec un ami", "Allô ? Ah, salut ! Ça fait plaisir de t'entendre."),
                ("Un peu hésitant, on cherche ses mots", "Alors euh… attends, laisse-moi réfléchir… ouais, ce week-end, j'ai pas fait grand-chose."),
                ("Ça revient, enjoué, le débit s'accélère", "Ah si ! Samedi, j'ai fait un tour au marché, et franchement, les fraises, c'était incroyable."),
                ("Petit rire", "Bon, j'en ai mangé la moitié sur le chemin du retour."),
                ("Surpris, vraie question", "Attends, quoi ? Tu pars vraiment au Japon le mois prochain ?"),
                ("Plus calme, posé", "C'est une super idée, hein. Moi, j'ai toujours eu envie d'y aller."),
                ("Comme si l'autre parlait : acquiescements courts", "Mm-hm… ouais… ah ouais, carrément… d'accord."),
                ("Un peu agacé, puis on se reprend", "Ah non, mais le boulot en ce moment, c'est n'importe quoi. Enfin bref."),
                ("Chaleureux, on relance", "Allez, raconte-moi tout, je t'écoute."),
            ]
        }
        return [
            ("Natural, like a phone call with a friend", "Hello? Oh, hey! It's so good to hear from you."),
            ("A bit hesitant, searching for words", "So, um… wait, let me think… yeah, I didn't do much this weekend, honestly."),
            ("It comes back, upbeat, speeding up", "Oh, actually! On Saturday I went to the farmers' market, and the strawberries were amazing."),
            ("Small laugh", "Well, I ate half of them on the way home."),
            ("Surprised, a real question", "Wait, what? You're really going to Japan next month?"),
            ("Calmer, settled", "That's a great idea, you know. I've always wanted to go."),
            ("As if the other person were talking: short acknowledgements", "Mm-hm… yeah… oh, totally… right."),
            ("A little annoyed, then letting it go", "Oh no, work has been a total mess lately. Anyway."),
            ("Warm, handing the turn back", "Come on, tell me everything, I'm listening."),
        ]
    }
}

@MainActor @Observable
final class VoiceRecorder {
    private(set) var recording = false
    private(set) var seconds = 0.0
    private(set) var level: Float = 0
    private(set) var take: URL?
    private var recorder: AVAudioRecorder?
    private var player: AVAudioPlayer?
    private var timer: Timer?

    func start() {
        let dir = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("Haru Studio")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "-")
        let url = dir.appendingPathComponent("recorded-voice-\(stamp).caf")
        let settings: [String: Any] = [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 48_000, AVNumberOfChannelsKey: 1,
                                       AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true]
        guard let recorder = try? AVAudioRecorder(url: url, settings: settings) else {
            StudioLog.write("voice recording: cannot open \(url.lastPathComponent)")
            return
        }
        recorder.isMeteringEnabled = true
        guard recorder.record() else {
            StudioLog.write("voice recording: the microphone did not start")
            return
        }
        self.recorder = recorder
        if let take, take != url { try? FileManager.default.removeItem(at: take) }  // a new take replaces the unused one
        take = nil
        recording = true
        seconds = 0
        timer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self, let recorder = self.recorder else { return }
                recorder.updateMeters()
                self.level = pow(10, recorder.averagePower(forChannel: 0) / 20)
                self.seconds = recorder.currentTime
            }
        }
    }

    func stop() {
        timer?.invalidate()
        timer = nil
        recorder?.stop()
        take = recorder?.url
        recorder = nil
        recording = false
        level = 0
    }

    func listen() {
        guard let take else { return }
        player = try? AVAudioPlayer(contentsOf: take)
        player?.play()
    }

    /// Drops an unused take (the sheet was closed without choosing it).
    func discard() {
        if recording { stop() }
        player?.stop()
        if let take { try? FileManager.default.removeItem(at: take) }
        take = nil
    }
}

struct RecordVoiceSheet: View {
    @Bindable var model: StudioModel
    @State private var recorder = VoiceRecorder()
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Record a voice for Haru").font(.title2.bold())
            Text("Haru carries on in the voice and the manner of this clip: speak it like a phone call, not like a reading. Follow the cues, change the words if they feel stiff. 30 to 60 s, one voice, a quiet room, about 30 cm from the microphone (the system's default input). Only record a voice you have the right to use.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    ForEach(Array(VoiceScript.lines(language: model.language).enumerated()), id: \.offset) { _, line in
                        VStack(alignment: .leading, spacing: 2) {
                            Text(line.0).font(.caption.italic()).foregroundStyle(.orange)
                            Text(line.1).font(.title3)
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(minHeight: 280)
            HStack(spacing: 12) {
                Button(recorder.recording ? "Stop" : (recorder.take == nil ? "Record" : "Record again")) {
                    recorder.recording ? recorder.stop() : recorder.start()
                }
                .keyboardShortcut(.space, modifiers: [])
                Text(String(format: "%.0f s", recorder.seconds)).monospacedDigit()
                    .foregroundStyle(recorder.seconds >= 30 ? .green : .secondary)
                GeometryReader { g in
                    ZStack(alignment: .leading) {
                        Capsule().fill(.quaternary)
                        Capsule().fill(.red).frame(width: g.size.width * CGFloat(min(1, sqrt(recorder.level) * 2)))
                    }
                }
                .frame(height: 8)
                Button("Listen") { recorder.listen() }.disabled(recorder.take == nil || recorder.recording)
            }
            HStack {
                Spacer()
                Button("Cancel") { recorder.discard(); dismiss() }.keyboardShortcut(.cancelAction)
                Button("Use this voice") {
                    if let take = recorder.take {
                        StudioLog.write(String(format: "voice recording: %.0f s -> %@", recorder.seconds, take.lastPathComponent))
                        model.voiceURL = take
                    }
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
                .disabled(recorder.take == nil || recorder.recording)
            }
        }
        .padding(20)
        .frame(width: 560, height: 600)
    }
}
