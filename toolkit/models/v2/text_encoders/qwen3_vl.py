import torch
import torch.nn.functional as F
from transformers import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLModel,
    Qwen3VLTextModel,
)

from .._mixin import OstrisTransformersMixin


def patch_qwen_vl_patch_embed(model) -> int:
    """Qwen-VL's vision patch_embed is a Conv3d whose kernel == stride, i.e. a plain
    linear projection of each flattened patch. bf16 Conv3d has no fast cuDNN kernel and
    falls back to a slow, GPU-underutilizing path. Swap it for the equivalent F.linear
    (a GEMM). The weight is read lazily so this survives later .to(device)/dtype moves.
    Returns the number of patch_embed modules patched."""
    patched = 0
    for module in model.modules():
        proj = getattr(module, "proj", None)
        if isinstance(proj, torch.nn.Conv3d) and tuple(proj.kernel_size) == tuple(
            proj.stride
        ):

            def fast_forward(hidden_states, _proj=proj):
                w = _proj.weight.reshape(_proj.weight.shape[0], -1)
                x = hidden_states.view(-1, w.shape[1]).to(w.dtype)
                return F.linear(x, w, _proj.bias)

            module.forward = fast_forward
            patched += 1
    return patched


class Qwen3VLTextEncoder(Qwen3VLForConditionalGeneration, OstrisTransformersMixin):
    """Qwen3-VL conditioning stack (krea2, mageflow, nucleus_image, ideogram4,
    minimax_h3, ...). Loads from a checkpoint's text_encoder/ subfolder or a
    raw Qwen repo (pass subfolder=\"\" for the latter)."""

    aitk_subfolder = "text_encoder"
    aitk_processor_subfolder = "processor"

    @classmethod
    def get_transformer_block_names(cls):
        return ["model.language_model.layers"]

    @classmethod
    def convert_state_dict_on_load(cls, state_dict):
        """Single-file (ComfyUI repack) checkpoints: accept the older comfy key
        layout (``model.layers.*`` / ``visual.*``) next to the transformers one,
        and materialize the tied ``lm_head`` the files omit."""
        out = {}
        for key, value in state_dict.items():
            if key.startswith("model.layers.") or key in ("model.embed_tokens.weight", "model.norm.weight"):
                key = "model.language_model." + key[len("model.") :]
            elif key.startswith("visual."):
                key = "model." + key
            out[key] = value
        embed = out.get("model.language_model.embed_tokens.weight")
        if "lm_head.weight" not in out and embed is not None:
            out["lm_head.weight"] = embed
        return out

    def drop_vision_tower(self):
        """Text-only conditioning: the vision tower is dead weight — drop it to
        free VRAM and skip loading its (bf16-slow) Conv3d patch_embed."""
        if getattr(self.model, "visual", None) is not None:
            self.model.visual = None
        return self

    def patch_vision_patch_embed(self) -> int:
        """Keep the vision tower (reference images ride into the embeddings)
        but swap its Conv3d patch_embed for an equivalent GEMM."""
        return patch_qwen_vl_patch_embed(self)


class Qwen3VLComfyEncoder(Qwen3VLTextEncoder):
    """Qwen3-VL from a ComfyUI single file (int8 convrot or bf16) used purely for
    hidden-state conditioning.

    Same key layout and forward as :class:`Qwen3VLTextEncoder`, but the tied LM
    head is dropped. The Comfy repack stores the tied embedding table as integer
    codes, and ``load_state_dict(assign=True)`` cannot put those into a float,
    grad-requiring ``lm_head.weight`` Parameter. Conditioning only reads
    ``hidden_states``, so the head is dead weight anyway.
    """

    # int8 repack keeps its non-quantized norms/mlp at the file's bf16; unify
    # them with the requested compute dtype (T4 fp16) like the other encoders.
    aitk_cast_quantized_load = True

    @classmethod
    def aitk_from_config(cls, config):
        # no tied LM head: also drop the tie so the meta build never links it to
        # the (later replaced, int8) embedding table
        config.tie_word_embeddings = False
        model = super().aitk_from_config(config)
        model.lm_head = torch.nn.Identity()
        return model

    @classmethod
    def convert_state_dict_on_load(cls, state_dict):
        out = super().convert_state_dict_on_load(state_dict)
        out.pop("lm_head.weight", None)
        return out


class Qwen3VLModelEncoder(Qwen3VLModel, OstrisTransformersMixin):
    """The inner Qwen3-VL base model (what AutoModel resolves): its
    last_hidden_state is the instruction feature boogu_image / ideogram4
    consume."""

    aitk_subfolder = "text_encoder"
    aitk_tokenizer_subfolder = "tokenizer"

    @classmethod
    def get_transformer_block_names(cls):
        return ["language_model.layers"]

    def drop_vision_tower(self):
        if getattr(self, "visual", None) is not None:
            self.visual = None
        return self

    def patch_vision_patch_embed(self) -> int:
        return patch_qwen_vl_patch_embed(self)


class Qwen3VLTextOnlyEncoder(Qwen3VLTextModel, OstrisTransformersMixin):
    """The Qwen3-VL text tower alone (prx_pixel)."""

    aitk_subfolder = "text_encoder"
    aitk_tokenizer_subfolder = "tokenizer"

    @classmethod
    def get_transformer_block_names(cls):
        return ["layers"]
