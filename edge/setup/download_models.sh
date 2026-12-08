#!/usr/bin/env bash
# Download one VLM (language model + multimodal projector, both Q8_0) as GGUF from Hugging Face.
# Chạy trên board. Biến môi trường: VLM (smolvlm | lfm25, mặc định smolvlm), MODELS_DIR (mặc định ~/edge_vlm/models),
# WGET_ARGS (thêm cho wget, ví dụ "-4" khi mạng phân giải được IPv6 nhưng không kết nối được: wget treo ở timeout IPv6).
set -euo pipefail

DIR="${MODELS_DIR:-${EDGE_ROOT:-$HOME/edge_vlm}/models}"
case "${VLM:-smolvlm}" in
    smolvlm)  # baseline giai đoạn A (ggml-org)
        BASE="https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/main"
        FILES=(SmolVLM-500M-Instruct-Q8_0.gguf mmproj-SmolVLM-500M-Instruct-Q8_0.gguf) ;;
    lfm25)    # ứng viên so sánh (LiquidAI); giấy phép LFM Open License v1.0, xem ARCHITECTURE.md mục 11
        BASE="https://huggingface.co/LiquidAI/LFM2.5-VL-450M-GGUF/resolve/main"
        FILES=(LFM2.5-VL-450M-Q8_0.gguf mmproj-LFM2.5-VL-450m-Q8_0.gguf) ;;
    *)
        echo "unknown VLM '${VLM}': expected smolvlm or lfm25" >&2
        exit 2 ;;
esac
read -r -a EXTRA <<< "${WGET_ARGS:-}"

mkdir -p "$DIR"
for f in "${FILES[@]}"; do
    # -c: tải tiếp nếu lần trước bị ngắt
    wget -c "${EXTRA[@]}" -O "$DIR/$f" "$BASE/$f"
done

# checksum ghi kèm kết quả benchmark: biết chính xác file model đã dùng; tính lại cho mọi model trong thư mục
(cd "$DIR" && sha256sum ./*.gguf | tee SHA256SUMS)
ls -lh "$DIR"
