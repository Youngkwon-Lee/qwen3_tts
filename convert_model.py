"""safetensors를 pytorch bin으로 변환 (mmap 우회)"""
import json
import struct
import torch
import os

def convert_safetensors_to_bin(safetensors_path, output_path):
    """safetensors 파일을 직접 파싱하여 pytorch bin으로 변환 (mmap 미사용)"""
    print(f"변환 중: {safetensors_path}")

    with open(safetensors_path, "rb") as f:
        # 헤더 길이 읽기 (첫 8바이트)
        header_size = struct.unpack("<Q", f.read(8))[0]
        # 헤더 JSON 읽기
        header_json = f.read(header_size).decode("utf-8")
        header = json.loads(header_json)
        # 데이터 시작 오프셋
        data_offset = 8 + header_size

        state_dict = {}
        dtype_map = {
            "F32": torch.float32,
            "F16": torch.float16,
            "BF16": torch.bfloat16,
            "I64": torch.int64,
            "I32": torch.int32,
            "I16": torch.int16,
            "I8": torch.int8,
            "U8": torch.uint8,
            "BOOL": torch.bool,
        }

        count = 0
        total = len([k for k in header if k != "__metadata__"])

        for key, info in header.items():
            if key == "__metadata__":
                continue
            count += 1
            dtype_str = info["dtype"]
            shape = info["shape"]
            offsets = info["data_offsets"]
            start, end = offsets

            dtype = dtype_map[dtype_str]
            num_bytes = end - start

            f.seek(data_offset + start)
            raw = f.read(num_bytes)
            tensor = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(shape)
            state_dict[key] = tensor

            if count % 50 == 0 or count == total:
                print(f"  [{count}/{total}] {key}")

    print(f"저장 중: {output_path}")
    torch.save(state_dict, output_path)
    print("변환 완료!")

if __name__ == "__main__":
    model_dir = "./Qwen3-TTS-12Hz-0.6B-Base"

    # 메인 모델 변환
    st_path = os.path.join(model_dir, "model.safetensors")
    bin_path = os.path.join(model_dir, "model.bin")
    if os.path.exists(st_path) and not os.path.exists(bin_path):
        convert_safetensors_to_bin(st_path, bin_path)

    # speech_tokenizer 변환
    st_path2 = os.path.join(model_dir, "speech_tokenizer", "model.safetensors")
    bin_path2 = os.path.join(model_dir, "speech_tokenizer", "model.bin")
    if os.path.exists(st_path2) and not os.path.exists(bin_path2):
        convert_safetensors_to_bin(st_path2, bin_path2)
