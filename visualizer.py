import argparse
import matplotlib.pyplot as plt
import numpy as np
import os
import simpleaudio as sa
import sounddevice as sd
from scipy.io import wavfile
import time
import sys
import subprocess
import tempfile
import wave
import shutil


class FMSignalVisualizerCLI:
    def __init__(
        self,
        filepath: str | None = None,
        record_duration: float = 0,
        carrier_freq: float = 1000.0,
        mod_depth: float = 500.0,
    ) -> None:
        self.original_signal: np.ndarray | None = None
        self.original_samplerate: int | None = None
        self.modulated_signal: np.ndarray | None = None
        self.time_axis_original: np.ndarray | None = None
        self.time_axis_modulated: np.ndarray | None = None

        self.play_obj: sa.PlayObject | None = None
        self.play_proc: subprocess.Popen | None = None
        self.current_temp_wav: str | None = None

        self.carrier_freq = carrier_freq
        self.mod_depth = mod_depth

        if filepath:
            self.load_wav_file(filepath)
        elif record_duration > 0:
            self.start_recording(record_duration)

        if self.original_signal is not None:
            self.modulate_signal()

    def load_wav_file(self, filepath: str) -> None:
        try:
            samplerate, signal = wavfile.read(filepath)
            if len(signal.shape) > 1:
                signal = signal.mean(axis=1)

            self.original_signal = signal.astype(np.float32) / np.iinfo(signal.dtype).max
            self.original_samplerate = samplerate
            duration = len(self.original_signal) / self.original_samplerate
            self.time_axis_original = np.linspace(
                0, duration, len(self.original_signal), endpoint=False
            )
            print(f"Loaded '{filepath}' successfully.")
        except Exception as e:
            print(f"Error loading WAV file: {e}")
            self.original_signal = None

    def start_recording(self, duration: float) -> None:
        try:
            self.original_samplerate = 44100
            print(f"Recording for {duration} seconds...")
            recording = sd.rec(
                int(duration * self.original_samplerate),
                samplerate=self.original_samplerate,
                channels=1,
                dtype="float32",
            )
            sd.wait()
            self.original_signal = recording.flatten()
            self.time_axis_original = np.linspace(
                0, duration, len(self.original_signal), endpoint=False
            )
            print("Recording finished.")
        except Exception as e:
            print(f"Could not record audio: {e}")

    def modulate_signal(self) -> None:
        if self.original_signal is None or self.original_samplerate is None:
            return

        modulating_signal = self.original_signal / np.max(
            np.abs(self.original_signal)
        )
        integrated_modulator = (
            np.cumsum(modulating_signal) / self.original_samplerate
        )

        t = self.time_axis_original
        carrier = np.cos(
            2 * np.pi * self.carrier_freq * t + 2 
            * np.pi * self.mod_depth 
            * integrated_modulator
        )

        original_amplitude_envelope = np.abs(modulating_signal)
        self.modulated_signal = carrier * original_amplitude_envelope
        self.time_axis_modulated = t

    def plot_signals(self, output_path: str | None = None) -> None:
        if self.original_signal is None:
            print("No data to plot.")
            return

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

        ax1.plot(self.time_axis_original, self.original_signal, linewidth=0.5)
        ax1.set_title("Originalus Signalas")
        ax1.set_ylabel("Amplitudė")
        ax1.grid(True, alpha=0.5)

        if self.modulated_signal is not None:
            ax2.plot(self.time_axis_modulated, self.modulated_signal, linewidth=0.5)
        ax2.set_title("Moduliuotas Signalas")
        ax2.set_xlabel("Laikas (s)")
        ax2.set_ylabel("Amplitudė")
        ax2.grid(True, alpha=0.5)

        fig.tight_layout()

        if output_path:
            try:
                plt.savefig(output_path, dpi=300)
                print(f"Plot saved to {output_path}")
            except Exception as e:
                print(f"Error saving plot: {e}")
        else:
            plt.show()

    def play_audio(self, signal_type: str = "modulated") -> None:
        signal_to_play = None
        samplerate = self.original_samplerate

        if signal_type == "original" and self.original_signal is not None:
            signal_to_play = self.original_signal
        elif signal_type == "modulated" and self.modulated_signal is not None:
            signal_to_play = self.modulated_signal
        else:
            print(f"No '{signal_type}' audio to play.")
            return
            
        if samplerate is None:
            print("Sample rate not set.")
            return

        self.stop_audio()

        try:
            audio_data = (signal_to_play * 32767).astype(np.int16)
            use_afplay = sys.platform == "darwin" and shutil.which("afplay") is not None
            if use_afplay:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    self.current_temp_wav = tmp.name
                with wave.open(self.current_temp_wav, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(samplerate)
                    wf.writeframes(audio_data.tobytes())

                self.play_proc = subprocess.Popen(["afplay", self.current_temp_wav])
                print(f"Playing {signal_type} audio. 'stop' or press Ctrl+C to stop.")
            else:
                self.play_obj = sa.play_buffer(audio_data, 1, 2, samplerate)
                print(f"Playing {signal_type} audio. 'stop' or press Ctrl+C to stop.")

        except Exception as e:
            print(f"Could not play audio: {e}")

    def stop_audio(self) -> None:
        if self.play_obj and self.play_obj.is_playing():
            self.play_obj.stop()
        self.play_obj = None

        if self.play_proc:
            if self.play_proc.poll() is None:
                self.play_proc.terminate()
                try:
                    self.play_proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self.play_proc.kill()
            self.play_proc = None

        if self.current_temp_wav and os.path.exists(self.current_temp_wav):
            try:
                os.remove(self.current_temp_wav)
            finally:
                self.current_temp_wav = None

    def save_audio(self, output_filename: str) -> None:
        if self.modulated_signal is None or self.original_samplerate is None:
            print("No modulated audio to save.")
            return

        try:
            scaled_signal = (self.modulated_signal * 32767).astype(np.int16)
            wavfile.write(output_filename, self.original_samplerate, scaled_signal)
            print(f"Modulated audio saved to {output_filename}")
        except Exception as e:
            print(f"Error saving audio: {e}")

    def display_info(self) -> None:
        info = (
            f"FM Modulation Parameters:\n"
            f"- Carrier Frequency: {self.carrier_freq} Hz\n"
            f"- Modulation Depth: {self.mod_depth}"
        )
        print(info)
        if self.original_signal is not None and self.original_samplerate is not None:
            duration = len(self.original_signal) / self.original_samplerate
            print(f"- Source duration: {duration:.2f}s")
            print(f"- Source sample rate: {self.original_samplerate} Hz")
        else:
            print("- No source audio loaded.")

def main():
    parser = argparse.ArgumentParser(description="Frequency Modulation Audio Tool CLI")
    
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--input", help="Input WAV file path.")
    source_group.add_argument("--record", type=float, help="Record from microphone for a given duration in seconds.")

    parser.add_argument("--fc", type=float, default=1000.0, help="Carrier frequency in Hz. Default is 1000.")
    parser.add_argument("--kf", type=float, default=500.0, help="Modulation depth. Default is 500.")
    
    parser.add_argument("--action", choices=["info", "plot", "play-original", "play-modulated", "save-audio"], help="Action to perform. If not provided, enters interactive mode.")
    parser.add_argument("--output", help="Output file path for saving plots or audio.")

    args = parser.parse_args()

    visualizer = FMSignalVisualizerCLI(args.input, args.record, args.fc, args.kf)
    
    if visualizer.original_signal is None:
        return

    if args.action:
        if args.action == "info":
            visualizer.display_info()
        elif args.action == "plot":
            visualizer.plot_signals(args.output)
        elif args.action == "play-original":
            visualizer.play_audio("original")
            while (visualizer.play_obj and visualizer.play_obj.is_playing()) or \
                  (visualizer.play_proc and visualizer.play_proc.poll() is None):
                time.sleep(0.1)
        elif args.action == "play-modulated":
            visualizer.play_audio("modulated")
            while (visualizer.play_obj and visualizer.play_obj.is_playing()) or \
                  (visualizer.play_proc and visualizer.play_proc.poll() is None):
                time.sleep(0.1)
        elif args.action == "save-audio":
            if args.output:
                visualizer.save_audio(args.output)
            else:
                print("Error: --output filename must be provided for save-audio action.")
        return

    print("Entering interactive mode. Type 'help' for commands.")
    while True:
        try:
            command = input("> ").strip().lower().split()
            if not command:
                continue

            action = command[0]

            if action == "exit":
                visualizer.stop_audio()
                break
            elif action == "help":
                print_help()
            elif action == "info":
                visualizer.display_info()
            elif action == "plot":
                visualizer.plot_signals()
            elif action == "play":
                which = command[1] if len(command) > 1 else "modulated"
                if which in ["original", "modulated"]:
                    visualizer.play_audio(which)
                else:
                    print("Usage: play [original|modulated]")
            elif action == "stop":
                visualizer.stop_audio()
            elif action == "fc":
                if len(command) > 1:
                    try:
                        new_fc = float(command[1])
                        visualizer.carrier_freq = new_fc
                        visualizer.modulate_signal()
                        print(f"Set carrier frequency to {new_fc} Hz and re-modulated.")
                    except ValueError:
                        print("Invalid frequency. Please provide a number.")
                else:
                    print("Usage: fc <value>")
            elif action == "kf":
                if len(command) > 1:
                    try:
                        new_kf = float(command[1])
                        visualizer.mod_depth = new_kf
                        visualizer.modulate_signal()
                        print(f"Set modulation depth to {new_kf} and re-modulated.")
                    except ValueError:
                        print("Invalid depth. Please provide a number.")
                else:
                    print("Usage: kf <value>")
            elif action == "save-audio":
                if len(command) > 1:
                    visualizer.save_audio(command[1])
                else:
                    print("Usage: save-audio <filepath>")
            elif action == "save-plot":
                output_path = command[1] if len(command) > 1 else "fm_plot.png"
                visualizer.plot_signals(output_path)
            else:
                print("Unknown command. Type 'help' for a list of commands.")

        except KeyboardInterrupt:
            visualizer.stop_audio()
            print("\nExiting interactive mode.")
            break
        except Exception as e:
            print(f"An error occurred: {e}")

def print_help():
    help_text = """
        Available commands:
        info                - Display information about the signals and parameters.
        plot                - Show a plot of the original and modulated signals.
        play [original|modulated] - Play audio. Plays modulated by default.
        stop                - Stop audio playback.
        fc <value>          - Set a new carrier frequency and re-modulate.
        kf <value>          - Set a new modulation depth and re-modulate.
        save-audio <filepath> - Save the modulated audio to a WAV file.
        save-plot [filepath] - Save the plot of the signals. Defaults to fm_plot.png
        help                - Show this help message.
        exit                - Exit the application.
    """
    print(help_text)


if __name__ == "__main__":
    main()
