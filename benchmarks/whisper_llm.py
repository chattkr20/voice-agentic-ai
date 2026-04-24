import time
import whisper

start = time.perf_counter()

model = whisper.load_model("small")
result = model.transcribe("single_speaker.mp3", beam_size = 4)

for segment in result["segments"]:
    print(f"[{segment['start']:.2f} - {segment['end']:.2f}] {segment['text']}")


end = time.perf_counter()
print("Time taken:", end - start, "seconds")