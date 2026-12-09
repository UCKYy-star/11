"""Precompute the Krea 2 text embeddings for a dataset folder.

Krea 2's text encoder is Qwen3-VL-4B (~4.9 GB int8 / ~8.8 GB bf16) and the DiT
is ~13.5 GB int8. On a free Colab T4 (16 GB VRAM / ~12.7 GB system RAM) the two
do not fit at the same time. This script loads *only* the text encoder, writes
the same `_t_e_cache/*.safetensors` files the trainer would write, and exits.
Training can then run with:

    model_kwargs:
      precomputed_text_embeddings: true

so the encoder is never loaded during the training sessions (the int8 DiT gets
the whole memory budget).

The cache key matches toolkit/dataloader_mixins.py exactly:
`caption` + `text_embedding_space_version` ("krea2") + version 1.

Usage (from the ai-toolkit root):

    python scripts/cache_krea2_text_embeddings.py \
        --dataset /content/drive/MyDrive/krea2_dataset \
        --caption-ext txt \
        --trigger-word "sks style"

Use the same trigger word / default caption / caption ext as the training job.
Run it again whenever captions or the trigger word change.

Notes:
  * `caption_dropout_rate > 0` is supported: the dropout (blank / trigger-only)
    embedding is cached next to the normal one.
  * Diff output preservation is not cached by this script.
  * The dataset should contain `image.jpg` + `image.txt` pairs. A missing or
    empty caption file uses `--default-caption` (empty string by default).

The cache key is the final caption string, so any option that rewrites it must
match the job exactly. The training job must therefore keep:
  * `shuffle_tokens: false`  -- the trainer shuffles per item at cache time,
    which is random and cannot be reproduced here;
  * `random_triggers` unset  -- appended randomly after hashing;
  * no regularization datasets and no control images  -- this script only
    caches plain text prompts (token_dropout_rate is already disabled by the
    trainer whenever cache_text_embeddings is on, so it needs no action).
"""

import argparse
import base64
import gc
import hashlib
import json
import os
import sys
from collections import OrderedDict

import torch

TOOLKIT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOOLKIT_ROOT)

from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds  # noqa: E402
from toolkit.data_loader import image_extensions  # noqa: E402
from toolkit.prompt_utils import inject_trigger_into_prompt  # noqa: E402
from toolkit.models.v2.resolver import resolve_component_file  # noqa: E402
from toolkit.models.v2.text_encoders.qwen3_vl import (  # noqa: E402
    Qwen3VLComfyEncoder,
)
from transformers import AutoTokenizer, Qwen2TokenizerFast  # noqa: E402

# Vendor config/tokenizer source for the single-file text encoder weights. Kept
# in sync with krea2.py's QWEN3_VL_PATH (not imported from there so this script
# never pulls in the diffusion model / accelerator stack).
QWEN3_VL_PATH = "Qwen/Qwen3-VL-4B-Instruct"

from extensions_built_in.diffusion_models.krea2.src.text_encoder import (  # noqa: E402
    SELECT_LAYERS,
    encode_krea_prompt,
)

TEXT_EMBEDDING_SPACE_VERSION = "krea2"
TEXT_EMBEDDING_VERSION = 1
MAX_TEXT_LENGTH = 512

# Comfy-Org publishes the exact Qwen3-VL-4B repack Krea 2 ships with, including
# the int8 convrot variant the toolkit keeps pre-quantized.
DEFAULT_TE = (
    "Comfy-Org/Krea-2/text_encoders/qwen3vl_4b_int8_convrot.safetensors"
)


def iter_images(folder: str):
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in sorted(files):
            if name.startswith("."):
                continue
            if not name.lower().endswith(tuple(image_extensions)):
                continue
            path = os.path.join(root, name)
            # AiToolkitDataset drops anything under a `_controls` folder; keep the
            # cache to exactly the images the trainer will actually enumerate.
            if os.path.basename(os.path.dirname(path)) == "_controls":
                continue
            yield path


def read_caption(image_path: str, caption_ext: str, default_caption: str | None) -> str:
    caption_path = os.path.splitext(image_path)[0] + caption_ext
    if os.path.exists(caption_path):
        with open(caption_path, "r", encoding="utf-8") as f:
            caption = f.read()
        if caption.strip() == "" and default_caption is not None:
            caption = default_caption
    else:
        caption = default_caption or ""
    return caption


def with_trigger(caption: str, trigger_word: str | None) -> str:
    # Mirrors FileItemDTO.get_caption(): a trigger is prepended when missing;
    # with no trigger, [trigger] / [name] placeholders are simply removed.
    return inject_trigger_into_prompt(
        caption,
        trigger=trigger_word,
        add_if_not_present=trigger_word is not None,
    )


def cache_path(image_path: str, caption: str) -> str:
    img_dir = os.path.dirname(image_path)
    te_dir = os.path.join(img_dir, "_t_e_cache")
    hash_dict = OrderedDict(
        [
            ("caption", caption),
            ("text_embedding_space_version", TEXT_EMBEDDING_SPACE_VERSION),
            ("text_embedding_version", TEXT_EMBEDDING_VERSION),
        ]
    )
    hash_input = json.dumps(hash_dict, sort_keys=True).encode("utf-8")
    hash_str = base64.urlsafe_b64encode(hashlib.md5(hash_input).digest()).decode(
        "ascii"
    )
    hash_str = hash_str.replace("=", "")
    stem = os.path.splitext(os.path.basename(image_path))[0]
    return os.path.join(te_dir, f"{stem}_{hash_str}.safetensors")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Folder of images + captions")
    parser.add_argument(
        "--caption-ext",
        default="txt",
        help="Caption extension (with or without a dot). Default: txt",
    )
    parser.add_argument("--trigger-word", default=None, help="Same as the job config")
    parser.add_argument(
        "--default-caption",
        default=None,
        help="Caption used when a .txt file is missing or empty",
    )
    parser.add_argument(
        "--caption-dropout",
        type=float,
        default=0.0,
        help="Also cache the dropout (blank/trigger-only) embedding when > 0",
    )
    parser.add_argument(
        "--te-name-or-path",
        default=None,
        help="Text encoder file / org/repo/path/file. Default: the int8 Comfy repack",
    )
    parser.add_argument("--qtype", default="convrot8", help="TE quantization type")
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--max-text-length", type=int, default=MAX_TEXT_LENGTH
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Re-encode files that already exist"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Only report what would be encoded"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Stop after N dataset items (testing)"
    )
    return parser.parse_args()


def load_text_encoder(te_path: str, qtype: str, dtype, device):
    hf_token = os.environ.get("HF_TOKEN") or None
    # folder="" keeps the repo-relative path (text_encoders/...) intact instead
    # of nesting it under MODELS_PATH/text_encoders/ again.
    te_file = resolve_component_file(
        te_path,
        "",
        component="Qwen3-VL text encoder",
        hf_token=hf_token,
        status_fn=print,
    )
    print(f"Loading text encoder from {te_file}")
    text_encoder = Qwen3VLComfyEncoder.load_model(
        te_file,
        dtype=dtype,
        config_path=QWEN3_VL_PATH,
        subfolder="",
        qtype=qtype,
        quantize_on_load=False,
        use_comfy_weights=True,
    )
    # Text-only conditioning: the vision tower is dead weight. Drop it before
    # the quantization/placement pass so its weights are never moved to the gpu.
    text_encoder.drop_vision_tower()
    text_encoder.aitk_post_load(
        qtype=qtype,
        dtype=dtype,
        device=device,
        quantize_device=device,
        use_comfy_weights=True,
    )
    # the int8 repack stores its non-quantized tensors at the original bf16;
    # unify them with the requested compute dtype (T4 fp16) so the text tower
    # does not mix bf16 norms with fp16 quantized GEMM outputs.
    text_encoder.to(dtype=dtype)
    text_encoder.eval()
    text_encoder.requires_grad_(False)
    return text_encoder


def main():
    args = parse_args()
    dataset = os.path.abspath(args.dataset)
    if not os.path.isdir(dataset):
        raise SystemExit(f"dataset folder not found: {dataset}")

    caption_ext = args.caption_ext
    if caption_ext and not caption_ext.startswith("."):
        caption_ext = "." + caption_ext

    images = list(iter_images(dataset))
    if args.limit is not None:
        images = images[: args.limit]
    if not images:
        raise SystemExit(f"no images found under {dataset}")

    records = []  # (cache_path, caption)
    for image_path in images:
        raw = read_caption(image_path, caption_ext, args.default_caption)
        caption = with_trigger(raw, args.trigger_word)
        records.append((cache_path(image_path, caption), caption))
        if args.caption_dropout > 0:
            blank = with_trigger("", args.trigger_word)
            records.append((cache_path(image_path, blank), blank))

    # De-duplicate identical targets (e.g. the normal caption and the blank
    # caption when there is no trigger word hash to the same file).
    dedup = OrderedDict()
    for path, caption in records:
        dedup.setdefault(path, caption)
    records = list(dedup.items())

    missing = [(p, c) for p, c in records if args.overwrite or not os.path.exists(p)]
    print(f"Dataset: {dataset}")
    print(f"Images:  {len(images)}")
    print(f"Cache records: {len(records)} ({len(records) - len(missing)} already cached)")
    print(f"To encode: {len(missing)}")

    if args.dry_run:
        for path, caption in missing[:10]:
            print(f"  {path}  <- {caption!r}")
        if len(missing) > 10:
            print(f"  ... and {len(missing) - 10} more")
        return

    # Manifest is only for humans; training never reads it. Write it even when
    # everything was already cached so the notebook check can confirm success.
    manifest = {
        "dataset": dataset,
        "caption_ext": caption_ext,
        "trigger_word": args.trigger_word,
        "default_caption": args.default_caption,
        "caption_dropout": args.caption_dropout,
        "text_embedding_space_version": TEXT_EMBEDDING_SPACE_VERSION,
        "text_embedding_version": TEXT_EMBEDDING_VERSION,
        "images": len(images),
        "cache_records": len(records),
        "encoded_this_run": len(missing),
    }
    manifest_path = os.path.join(dataset, "_t_e_cache", "krea2_cache_manifest.json")
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)

    if not missing:
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        print("Nothing to do.")
        return

    dtype = getattr(torch, args.dtype)
    device = torch.device(
        args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    )

    text_encoder = load_text_encoder(
        args.te_name_or_path or DEFAULT_TE, args.qtype, dtype, device
    )

    tokenizer = AutoTokenizer.from_pretrained(
        QWEN3_VL_PATH, max_length=args.max_text_length
    )
    processor = Qwen2TokenizerFast.from_pretrained(
        QWEN3_VL_PATH, max_length=args.max_text_length
    )

    # Encode one prompt at a time (Krea 2 stores natural-length per-prompt
    # features and pads to the batch max at the model call).
    for idx, (path, caption) in enumerate(missing, 1):
        features = encode_krea_prompt(
            text_encoder,
            tokenizer,
            processor,
            caption,
            max_length=args.max_text_length,
            select_layers=SELECT_LAYERS,
            dtype=dtype,
        )
        # (L, num_layers, hidden) -> (L, num_layers * hidden)
        features = features.reshape(features.shape[0], -1)
        AdvancedPromptEmbeds(
            text_embeds=[features.to("cpu", dtype=dtype)]
        ).save(path)
        if idx % 10 == 0 or idx == len(missing):
            print(f"  encoded {idx}/{len(missing)}")

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"Done. Cached {len(missing)} embeddings under {dataset}/_t_e_cache")

    del text_encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
