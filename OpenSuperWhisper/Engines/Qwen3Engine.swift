import AVFoundation
import FluidAudio
import Foundation

@available(macOS 15, *)
class Qwen3Engine: TranscriptionEngine {
    var engineName: String { "Qwen3" }

    private var asrManager: Qwen3AsrManager?
    private var isCancelled = false
    private var transcriptionTask: Task<String, Error>?

    var onProgressUpdate: ((Float) -> Void)?

    var isModelLoaded: Bool {
        asrManager != nil
    }

    func initialize() async throws {
        let variant: Qwen3AsrVariant = .f32
        let directory = try await Qwen3AsrModels.download(variant: variant)
        let manager = Qwen3AsrManager()
        try await manager.loadModels(from: directory)
        asrManager = manager
    }

    func transcribeAudio(url: URL, settings: Settings) async throws -> String {
        guard let asrManager = asrManager else {
            throw TranscriptionError.contextInitializationFailed
        }

        isCancelled = false
        onProgressUpdate?(0.02)

        // Convert audio file to 16kHz mono Float32 samples
        let converter = AudioConverter()
        let samples = try converter.resampleAudioFile(url)

        guard !samples.isEmpty else {
            return "No speech detected in the audio"
        }

        onProgressUpdate?(0.05)

        guard !isCancelled else { throw CancellationError() }

        // Determine language hint — default to Chinese for Qwen3
        let languageHint: String? = settings.selectedLanguage == "auto" ? "zh" : settings.selectedLanguage

        // Split into 30-second chunks if needed
        let sampleRate = 16000
        let maxChunkSamples = 30 * sampleRate
        let totalSamples = samples.count

        var results: [String] = []
        var offset = 0

        while offset < totalSamples {
            guard !isCancelled else { throw CancellationError() }

            let end = min(offset + maxChunkSamples, totalSamples)
            let chunk = Array(samples[offset..<end])

            let text = try await asrManager.transcribe(
                audioSamples: chunk,
                language: languageHint
            )

            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                results.append(trimmed)
            }

            let progress = 0.05 + Float(end) / Float(totalSamples) * 0.90
            onProgressUpdate?(progress)

            offset = end
        }

        onProgressUpdate?(0.95)

        var processedText = results.joined(separator: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)

        // Filter out non-target language characters when Chinese is selected
        if settings.selectedLanguage == "zh" {
            processedText = Self.filterChineseEnglish(processedText)
        }

        if settings.shouldApplyAsianAutocorrect && !processedText.isEmpty {
            processedText = AutocorrectWrapper.format(processedText)
        }

        onProgressUpdate?(1.0)

        return processedText.isEmpty ? "No speech detected in the audio" : processedText
    }

    func cancelTranscription() {
        isCancelled = true
        transcriptionTask?.cancel()
        transcriptionTask = nil
    }

    func getSupportedLanguages() -> [String] {
        return [
            "en", "zh", "yue", "ja", "ko", "vi", "th", "id", "ms", "hi",
            "ar", "tr", "ru", "de", "fr", "es", "pt", "it", "nl", "pl",
            "sv", "da", "fi", "cs", "fil", "fa", "el", "hu", "mk", "ro"
        ]
    }

    // MARK: - Language Filtering

    /// Keep only Chinese characters, English/ASCII, and common punctuation.
    /// Strips Japanese kana, Korean hangul, and other scripts.
    private static func filterChineseEnglish(_ text: String) -> String {
        let filtered = text.unicodeScalars.filter { s in
            let v = s.value
            if v <= 0x7F { return true }                    // ASCII
            if (0x4E00...0x9FFF).contains(v) { return true }  // CJK Unified Ideographs
            if (0x3400...0x4DBF).contains(v) { return true }  // CJK Extension A
            if (0x20000...0x2A6DF).contains(v) { return true } // CJK Extension B
            if (0x3000...0x3003).contains(v) { return true }  // CJK punctuation (。、〃)
            if (0x3008...0x3011).contains(v) { return true }  // CJK brackets 〈〉《》「」
            if (0xFF01...0xFF5E).contains(v) { return true }  // Fullwidth ASCII forms
            if (0x00A0...0x024F).contains(v) { return true }  // Latin extended
            return false
        }
        return String(String.UnicodeScalarView(filtered))
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
