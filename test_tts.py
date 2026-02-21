import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

MODEL_PATH = "./Qwen3-TTS-12Hz-0.6B-Base"

print("모델 로딩 중... (CPU 모드, 0.6B)")
tts = Qwen3TTSModel.from_pretrained(
    MODEL_PATH,
    device_map="cpu",
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    use_safetensors=False,
)
print("모델 로딩 완료!")

ref_audio = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-TTS-Repo/clone_2.wav"
ref_text = "Okay. Yeah. I resent you. I love you. I respect you. But you know what? You blew it! And thanks to you."

text = "안녕하세요, Qwen3 TTS 테스트입니다."

print("음성 생성 중... (CPU라 시간이 걸립니다)")
wavs, sr = tts.generate_voice_clone(
    text=text,
    language="Korean",
    ref_audio=ref_audio,
    ref_text=ref_text,
    max_new_tokens=1024,
)

sf.write("output_test.wav", wavs[0], sr)
print(f"완료! output_test.wav 저장됨 (sample rate: {sr})")
