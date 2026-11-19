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

    /// About 15 to 20 s of everyday speech in the preset's language (gender agreement where the language marks it).
    static func text(language: String, male: Bool) -> String {
        switch language {
        case "fr":
            "Bonjour, je suis \(male ? "content" : "contente") de te parler aujourd'hui. Le matin, je vais marcher au bord de la rivière, ça me vide la tête. J'aime bien discuter de tout : de technologie, d'histoire, de cuisine, et de ce qui se passe dans le monde. Et toi, qu'est-ce qui te passionne en ce moment ? Raconte-moi, je t'écoute."
        case "de":
            "Hallo, schön, dass wir heute miteinander reden. Morgens gehe ich am Fluss spazieren, das macht den Kopf frei. Ich unterhalte mich gern über alles Mögliche: Technik, Geschichte, Kochen und was gerade in der Welt passiert. Und du, wofür begeisterst du dich im Moment? Erzähl mal, ich höre dir zu."
        case "es":
            "Hola, me alegra mucho hablar contigo hoy. Por la mañana salgo a caminar junto al río, me despeja la cabeza. Me gusta hablar de todo: de tecnología, de historia, de cocina y de lo que pasa en el mundo. ¿Y a ti, qué te apasiona estos días? Cuéntame, te escucho."
        case "it":
            "Ciao, sono \(male ? "contento" : "contenta") di parlare con te oggi. La mattina vado a camminare lungo il fiume, mi schiarisce le idee. Mi piace parlare di tutto: di tecnologia, di storia, di cucina e di quello che succede nel mondo. E tu, che cosa ti appassiona in questo periodo? Raccontami, ti ascolto."
        case "pt":
            "Olá, fico muito contente de falar com você hoje. De manhã eu caminho na beira do rio, isso limpa a minha cabeça. Gosto de conversar sobre tudo: tecnologia, história, culinária e o que está acontecendo no mundo. E você, o que te empolga ultimamente? Me conta, estou ouvindo."
        case "nl":
            "Hoi, wat leuk dat we vandaag even praten. 's Ochtends wandel ik langs de rivier, dan wordt mijn hoofd weer helder. Ik praat graag over van alles: technologie, geschiedenis, koken en wat er in de wereld gebeurt. En jij, waar ben je tegenwoordig mee bezig? Vertel eens, ik luister."
        case "hi":
            "नमस्ते, आज तुमसे बात करके बहुत अच्छा लग रहा है। सुबह मैं नदी के किनारे टहलने \(male ? "जाता" : "जाती") हूँ, इससे मन हल्का हो जाता है। मुझे हर चीज़ के बारे में बात करना पसंद है: तकनीक, इतिहास, खाना बनाना, और दुनिया में क्या चल रहा है। और तुम, आजकल तुम्हें किस चीज़ का शौक है? बताओ, मैं सुन \(male ? "रहा" : "रही") हूँ।"
        case "ar":
            "مرحبا، أنا سعيد جدا بالحديث معك اليوم. في الصباح أتمشى على ضفة النهر، فهذا يريح رأسي. أحب الحديث عن كل شيء: التكنولوجيا والتاريخ والطبخ وما يحدث في العالم. وأنت، ما الذي يشغفك هذه الأيام؟ احك لي، أنا أسمعك."
        default:
            "Hi, I'm really glad to talk with you today. In the morning I go for a walk by the river, it clears my head. I like talking about everything: technology, history, cooking, and what's going on in the world. And you, what are you into these days? Tell me, I'm listening."
        }
    }

    /// Every preset of Voxtral TTS 4B, with its language.
    static let presets: [(preset: String, language: String, male: Bool)] = [
        ("casual_female", "en", false), ("casual_male", "en", true), ("cheerful_female", "en", false),
        ("neutral_female", "en", false), ("neutral_male", "en", true),
        ("fr_male", "fr", true), ("fr_female", "fr", false), ("de_male", "de", true), ("de_female", "de", false),
        ("es_male", "es", true), ("es_female", "es", false), ("it_male", "it", true), ("it_female", "it", false),
        ("pt_male", "pt", true), ("pt_female", "pt", false), ("nl_male", "nl", true), ("nl_female", "nl", false),
        ("ar_male", "ar", true), ("hi_male", "hi", true), ("hi_female", "hi", false),
    ]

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
