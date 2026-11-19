// VoxtralVoice.swift - a reference voice spoken by Voxtral TTS (convertvoxtral's VoxtralCLI), made on this Mac
// Copyright 2026 Vincent Gourbin
//
// Voxtral's 20 voice presets are embeddings of its own model, not audio, so Haru cannot read them: the CLI
// reads a short text with the preset and the clip becomes Haru's reference voice. Voxtral TTS weights are
// CC BY-NC 4.0: the clips stay in Application Support (never in the repository, never shipped).

import AppKit
import Foundation

enum VoxtralVoice {
    /// The preset for a card language and gender.
    static func preset(language: String, male: Bool) -> String {
        switch language {
        case "en": male ? "neutral_male" : "casual_female"
        case "fr", "de", "es", "it", "pt", "nl", "hi": "\(language)_\(male ? "male" : "female")"
        case "ar": "ar_male"
        default: male ? "neutral_male" : "neutral_female"
        }
    }

    static func text(language: String, male: Bool) -> String {
        if language == "fr" {
            return "Bonjour, je suis \(male ? "content" : "contente") de te parler aujourd'hui. Le matin, je vais marcher au bord de la rivière, ça me vide la tête. J'aime bien discuter de tout : de technologie, d'histoire, de cuisine, et de ce qui se passe dans le monde. Et toi, qu'est-ce qui te passionne en ce moment ? Raconte-moi, je t'écoute."
        }
        return "Hi, I'm really glad to talk with you today. In the morning I go for a walk by the river, it clears my head. I like talking about everything: technology, history, cooking, and what's going on in the world. And you, what are you into these days? Tell me, I'm listening."
    }

    /// VoxtralCLI: UserDefaults "voxtralCLI", then $VOXTRAL_CLI, then the PATH; otherwise the user picks it once.
    @MainActor static func cli() -> URL? {
        let candidates = [UserDefaults.standard.string(forKey: "voxtralCLI"), ProcessInfo.processInfo.environment["VOXTRAL_CLI"]]
            + (ProcessInfo.processInfo.environment["PATH"] ?? "").split(separator: ":").map { "\($0)/VoxtralCLI" }
        if let path = candidates.compactMap({ $0 }).first(where: { FileManager.default.isExecutableFile(atPath: $0) }) {
            return URL(fileURLWithPath: path)
        }
        let panel = NSOpenPanel()
        panel.message = "Choose VoxtralCLI (convertvoxtral), to make reference voices with Voxtral TTS"
        panel.canChooseDirectories = false
        guard panel.runModal() == .OK, let url = panel.url, FileManager.default.isExecutableFile(atPath: url.path) else { return nil }
        UserDefaults.standard.set(url.path, forKey: "voxtralCLI")
        return url
    }

    /// The clip of `preset` in `dir`, made by the CLI if missing (about 10 to 20 s on an M3 Max, 6-bit model).
    static func clip(cli: URL, preset: String, text: String, dir: URL) async throws -> URL {
        let url = dir.appendingPathComponent("voxtral-\(preset).wav")
        if FileManager.default.fileExists(atPath: url.path) { return url }
        let process = Process()
        process.executableURL = cli
        process.arguments = ["tts", text, "-o", url.path, "--voice", preset, "--model", "tts-4b-6bit", "--seed", "0"]
        let log = Pipe()
        process.standardOutput = log
        process.standardError = log
        try await withCheckedThrowingContinuation { (done: CheckedContinuation<Void, Error>) in
            process.terminationHandler = { _ in done.resume() }
            do { try process.run() } catch { done.resume(throwing: error) }
        }
        let output = String(data: log.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        guard process.terminationStatus == 0, FileManager.default.fileExists(atPath: url.path) else {
            throw NSError(domain: "VoxtralVoice", code: Int(process.terminationStatus),
                          userInfo: [NSLocalizedDescriptionKey: String(output.suffix(300))])
        }
        return url
    }
}
