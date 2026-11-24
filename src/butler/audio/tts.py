import sounddevice as sd
from kokoro_onnx import Kokoro


class VoiceSynthesizer:
    """Handles local text-to-speech execution using zero GPU VRAM.

    Attributes:
        model (Kokoro): The loaded ONNX TTS model locked to the CPU.
    """

    def __init__(
        self, model_path: str = "kokoro-v1.0.onnx", voices_path: str = "voices-v1.0.bin"
    ) -> None:
        """Initializes the TTS engine strictly on the CPU to protect gaming performance.

        Args:
            model_path: Path to the ONNX model weights.
            voices_path: Path to the binary voice profiles.
        """
        self.model = Kokoro(
            model_path,
            voices_path,
        )
        self._pre_warm()

    def _pre_warm(self) -> None:
        """Executes a silent synthesis to initialize the ONNX computation graph.

        Why we do this: Neural network runtimes often lazily initialize memory
        on the first inference pass. Pre-warming prevents a 1-2 second latency
        spike when you send your first actual prompt.
        """
        print("[System] Pre-warming ONNX graph...")
        # A single space character is enough to trigger the graph compilation
        self.model.create("Intialized", voice="bm_george", speed=1.0)

    def speak(self, text: str, voice: str = "af_heart", speed: float = 1.0) -> None:
        """Synthesizes text into audio and plays it synchronously.

        Args:
            text: The string to be spoken.
            voice: The voice profile ID to use (e.g., 'bm_george' for Jarvis).
            speed: Playback speed multiplier.
        """
        try:
            # 1. Generate the raw PCM audio array and the sample rate (fs)
            audio_array, sample_rate = self.model.create(text, voice=voice, speed=speed)

            sd.default.device = "pulse"
            # 2. Push the numpy array to the system's default audio sink
            sd.play(audio_array, sample_rate)

            # 3. Block the current thread until the playback buffer empties.
            # Without this, the terminal loop will print the next "You: " prompt
            # while the audio is still playing over the speakers.
            sd.wait()
        except Exception as e:
            print(f"[Audio Error] Failed to synthesize or play audio: {e}")
