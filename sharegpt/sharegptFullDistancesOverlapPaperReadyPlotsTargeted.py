

'''

export CUDA_VISIBLE_DEVICES=3
conda deactivate
cd spectralShift/
conda activate share4v
for StudyLayer in $(seq 0 31); do
    python sharegpt/sharegptFullDistancesOverlapPaperReadyPlotsTargeted.py --attck_type bsa --desired_norm_l_inf 0.005 --learningRate 0.001 --num_steps 1000 --AttackStartLayer 0 --numLayerstAtAtime 1 --VisionLayerTrack 0 --LanLayerTrack $StudyLayer --kthSingVec -10 --attackMode lan
done
for StudyLayer in $(seq 0 23); do
    python sharegpt/sharegptFullDistancesOverlapPaperReadyPlotsTargeted.py --attck_type bsa --desired_norm_l_inf 0.005 --learningRate 0.001 --num_steps 1000 --AttackStartLayer 0 --numLayerstAtAtime 1 --VisionLayerTrack $StudyLayer --LanLayerTrack 0 --kthSingVec 10 --attackMode vis
done
for StudyLayer in $(seq 0 31); do
    python sharegpt/sharegptFullDistancesOverlapPaperReadyPlotsTargeted.py --attck_type ega --desired_norm_l_inf 0.005 --learningRate 0.001 --num_steps 1000 --AttackStartLayer 0 --numLayerstAtAtime 1 --VisionLayerTrack 0 --LanLayerTrack $StudyLayer --kthSingVec -10 --attackMode lan
done
for StudyLayer in $(seq 0 23); do
    python sharegpt/sharegptFullDistancesOverlapPaperReadyPlotsTargeted.py --attck_type ega --desired_norm_l_inf 0.005 --learningRate 0.001 --num_steps 1000 --AttackStartLayer 0 --numLayerstAtAtime 1 --VisionLayerTrack $StudyLayer --LanLayerTrack 0 --kthSingVec 10 --attackMode vis
done
for StudyLayer in $(seq 0 31); do
    python sharegpt/sharegptFullDistancesOverlapPaperReadyPlotsTargeted.py --attck_type nllm --desired_norm_l_inf 0.005 --learningRate 0.001 --num_steps 1000 --AttackStartLayer 0 --numLayerstAtAtime 1 --VisionLayerTrack 0 --LanLayerTrack $StudyLayer --kthSingVec -10 --attackMode lan
done
for StudyLayer in $(seq 0 23); do
    python sharegpt/sharegptFullDistancesOverlapPaperReadyPlotsTargeted.py --attck_type nllm --desired_norm_l_inf 0.005 --learningRate 0.001 --num_steps 1000 --AttackStartLayer 0 --numLayerstAtAtime 1 --VisionLayerTrack $StudyLayer --LanLayerTrack 0 --kthSingVec 10 --attackMode vis
done
'''




import os
# MODIFIED vs Gemma (adopted from qwen/QwenUntargeted_BSA.py and
# qwen/QwenUntargeted_BSA_inference.py): this must be set before any CUDA/cuBLAS
# context is created for deterministic matmuls to actually take effect, so it
# has to come immediately after `import os`, before torch is imported.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"

import sys
import csv
import argparse
import random
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
# MODIFIED vs Qwen: ShareGPT4V is loaded through the share4v package (same as
# sharegpt/sharegptAttackBSA.py), not through transformers' Qwen classes.
from share4v.constants import (DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN,
                                DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX)
from share4v.conversation import conv_templates
from share4v.mm_utils import get_model_name_from_path, tokenizer_image_token
from share4v.model.builder import load_pretrained_model
from share4v.utils import disable_torch_init
import matplotlib.pyplot as plt

# ----------------------------
# Reproducibility
# MODIFIED vs Gemma: ported verbatim from the existing, known-working Qwen
# scripts (QwenUntargeted_BSA.py / QwenUntargeted_BSA_inference.py) rather
# than reusing Gemma's simpler set_seed/backend settings, so this file
# behaves identically to the scripts that already run cleanly on this model.
# In particular, disabling flash/mem-efficient SDPA and forcing the math
# (eager) attention backend avoids the non-deterministic / fused-kernel
# behavior those backends can introduce.
# ----------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(42)

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


criterion = nn.MSELoss()


def cos(a, b):
    a = a.view(-1)
    b = b.view(-1)
    a = F.normalize(a, dim=0)
    b = F.normalize(b, dim=0)
    return (a * b).sum()

def wasserstein_distance(tensor_a, tensor_b):
    tensor_a_flat = torch.flatten(tensor_a)
    tensor_b_flat = torch.flatten(tensor_b)
    tensor_a_sorted, _ = torch.sort(tensor_a_flat)
    tensor_b_sorted, _ = torch.sort(tensor_b_flat)
    wasserstein_dist = torch.mean(torch.abs(tensor_a_sorted - tensor_b_sorted))
    return wasserstein_dist

# ----------------------------
# Losses: GRILL + OA
# ----------------------------
def get_grill_l2(outputs, outputsN):
    loss = 0.0
    for h, hn in zip(outputs.hidden_states, outputsN.hidden_states):
        loss = loss + criterion(h, hn)
    return loss * criterion(h, hn)


def get_grill_wass(outputs, outputsN, startPos, endPos):
    loss = 0.0
    for h, hn in zip(outputs.hidden_states[startPos:endPos], outputsN.hidden_states[startPos:endPos]):
        loss = loss + wasserstein_distance(h, hn)
    return loss #* wasserstein_distance(h, hn)


def get_grill_cos(outputs, outputsN):
    loss = 0.0
    for h, hn in zip(outputs.hidden_states, outputsN.hidden_states):
        loss = loss + (1.0 - cos(h, hn)) ** 2
    return loss * (1.0 - cos(outputs.logits, outputsN.logits)) ** 2


def get_oa_l2(outputs, outputsN):
    return criterion(outputs.logits, outputsN.logits)


def get_oa_wass(outputs, outputsN):
    return wasserstein_distance(outputs.logits, outputsN.logits)


def get_oa_cos(outputs, outputsN):
    return (1.0 - cos(outputs.logits, outputsN.logits)) ** 2


# ----------------------------
# Utilities: image <-> tensor
# ----------------------------
def pil_to_tensor01(pil_img: Image.Image) -> torch.Tensor:
    """PIL RGB -> torch float tensor in [0,1], shape (1,3,H,W)"""
    arr = np.array(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # 1,3,H,W
    return t


def tensor01_to_pil(t01: torch.Tensor) -> Image.Image:
    """torch tensor [0,1], shape (1,3,H,W) or (3,H,W) -> PIL RGB"""
    if t01.dim() == 4:
        t01 = t01[0]
    t01 = t01.detach().cpu().clamp(0, 1)
    arr = (t01.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)


# ----------------------------
# Differentiable preprocessing (ShareGPT4V / CLIP-like)
# MODIFIED vs Qwen: ShareGPT4V uses a fixed-size CLIP ViT-L/14-336 pipeline
# (pad to square with image_mean -> resize shortest edge -> center crop ->
# normalize) instead of Qwen's dynamic-resolution patch packing. Taken
# verbatim from sharegpt/sharegptAttackBSA.py so the loaded perturbations
# line up exactly with how they were trained.
# ----------------------------
def _get_target_hw(image_processor):
    ip = image_processor
    crop = getattr(ip, "crop_size", None)
    size = getattr(ip, "size", None)

    target_h = target_w = None
    if isinstance(crop, dict):
        target_h = crop.get("height", None)
        target_w = crop.get("width", None)
    elif isinstance(crop, int):
        target_h = target_w = crop

    resize_short = None
    if isinstance(size, dict) and "shortest_edge" in size:
        resize_short = size["shortest_edge"]
    elif isinstance(size, dict) and "height" in size and "width" in size:
        resize_short = min(size["height"], size["width"])
    elif isinstance(size, int):
        resize_short = size

    if target_h is None or target_w is None:
        target_h = target_w = 224
    if resize_short is None:
        resize_short = min(target_h, target_w)

    return int(resize_short), int(target_h), int(target_w)


def resize_shortest_edge_keep_aspect(x: torch.Tensor, shortest_edge: int) -> torch.Tensor:
    _, _, H, W = x.shape
    scale = shortest_edge / min(H, W)
    newH = int(round(H * scale))
    newW = int(round(W * scale))
    return F.interpolate(x, size=(newH, newW), mode="bilinear", align_corners=False)


def center_crop(x: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    _, _, H, W = x.shape
    top = max((H - target_h) // 2, 0)
    left = max((W - target_w) // 2, 0)
    x_crop = x[:, :, top:top + target_h, left:left + target_w]

    pad_h = target_h - x_crop.shape[2]
    pad_w = target_w - x_crop.shape[3]
    if pad_h > 0 or pad_w > 0:
        x_crop = F.pad(x_crop, (0, max(pad_w, 0), 0, max(pad_h, 0)))
    return x_crop


def normalize_like_processor(x01: torch.Tensor, image_processor) -> torch.Tensor:
    mean = torch.tensor(image_processor.image_mean, dtype=x01.dtype, device=x01.device).view(1, 3, 1, 1)
    std = torch.tensor(image_processor.image_std, dtype=x01.dtype, device=x01.device).view(1, 3, 1, 1)
    return (x01 - mean) / std


def expand2square_diff(x01: torch.Tensor, background_color) -> torch.Tensor:
    _, C, H, W = x01.shape
    if H == W:
        return x01

    bg = torch.tensor(background_color, dtype=x01.dtype, device=x01.device).view(1, C, 1, 1)
    side = max(H, W)
    out = bg.expand(1, C, side, side).clone()

    if W > H:
        top = (W - H) // 2
        out[:, :, top:top + H, :] = x01
    else:
        left = (H - W) // 2
        out[:, :, :, left:left + W] = x01
    return out


def sharegpt_preprocess_differentiable(
    x01: torch.Tensor,
    image_processor,
    image_aspect_ratio: str = "pad",
    target_dtype: torch.dtype = None,
) -> torch.Tensor:
    x = x01
    if image_aspect_ratio == "pad":
        x = expand2square_diff(x, image_processor.image_mean)

    shortest_edge, th, tw = _get_target_hw(image_processor)
    x = resize_shortest_edge_keep_aspect(x, shortest_edge)
    x = center_crop(x, th, tw)
    x = normalize_like_processor(x, image_processor)

    # ShareGPT4V's mm_projector is fp16, so the images must be handed in as
    # fp16 (same as sharegptAttackBSA.py / run_share4v's `.half()`).
    if target_dtype is not None:
        x = x.to(dtype=target_dtype)
    return x


# ----------------------------
# Build template inputs ONCE (IMPORTANT)
# MODIFIED vs Qwen: ShareGPT4V conversation template with the <image>
# placeholder replaced by IMAGE_TOKEN_INDEX (from sharegptAttackBSA.py).
# ----------------------------
def build_template_inputs(tokenizer, question: str, model, model_path: str, device):
    model_name = get_model_name_from_path(model_path)

    qs = question
    if getattr(model.config, "mm_use_im_start_end", False):
        qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
    else:
        qs = DEFAULT_IMAGE_TOKEN + '\n' + qs

    if 'llama-2' in model_name.lower():
        conv_mode = "share4v_llama_2"
    elif "v1" in model_name.lower():
        conv_mode = "share4v_v1"
    elif "mpt" in model_name.lower():
        conv_mode = "mpt"
    else:
        conv_mode = "share4v_v0"

    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    input_ids = tokenizer_image_token(
        prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
    ).unsqueeze(0).to(device)
    attention_mask = torch.ones_like(input_ids)

    return {"input_ids": input_ids, "attention_mask": attention_mask}


# ----------------------------
# Generation helper (uses template, swaps images)
# MODIFIED vs Qwen: ShareGPT4V takes a single `images` tensor.
# ----------------------------
def run_generation_with_images(model, tokenizer, template_inputs, images, max_new_tokens=128):
    model.eval()
    input_ids = template_inputs["input_ids"].clone()

    with torch.no_grad():
        out_ids = model.generate(
            input_ids,
            images=images,
            do_sample=False,   # deterministic
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )

    gen_only = out_ids[:, input_ids.shape[1]:]
    return tokenizer.decode(gen_only[0], skip_special_tokens=True).strip()


def _drop_batch_dim_if_present(t):
    """
    ADDED vs Gemma (necessary correctness fix): Gemma's SigLIP vision tower
    and its language model both keep a leading batch dimension of size 1, so
    the original code's `InputToLayer[0]` reliably drops that batch dim and
    leaves a (N, d_model) tensor. Qwen2.5-VL's vision transformer instead
    runs on a single FLAT (total_tokens, hidden_dim) tensor with NO batch
    dimension at all (patches from the image are concatenated along dim 0
    directly). Blindly doing `InputToLayer[0]` on that tensor would select
    just the first patch/token instead of dropping a batch dim, and crashes
    downstream (F.normalize on a 1-D tensor with dim=1). This helper detects
    which convention we're in and handles both, so the same alignment
    functions work unchanged for vision (unbatched) and language (batched)
    hooks.
    """
    if t.dim() == 3 and t.shape[0] == 1:
        return t[0]
    return t


def getMeanAlignmentWithTopRightSingularVector(InputToLayer, topRightSingularVector):


    H = _drop_batch_dim_if_present(InputToLayer)
    V = topRightSingularVector
    V = V.to(H)

    H_hat = F.normalize(H, dim=1)
    V_hat = F.normalize(V, dim=1)

    coeffs = H_hat @ V_hat.T        # (N, k)

    # Energy per token (sum of squared coefficients)
    per_token_energy = (coeffs ** 2).sum(dim=1)  # (N,)

    #print("coeffs.shape", coeffs.shape)
    #print("coeffs.mean(dim=1).shape", coeffs.mean(dim=1).shape)

    #coeffHIst = coeffs.mean(dim=1)

    # Mean across tokens
    mean_energy = per_token_energy.mean().item()

    # MODIFIED: return the raw (un-reduced) coeffs instead of coeffs.mean(dim=1).
    # We need the pre-reduction coeffs so that, at the call site, we can compute
    # an L2 difference against another (original/weak/strong) coeffs tensor
    # BEFORE doing the token-wise averaging.
    return mean_energy, coeffs

def getMeanAlignmentWithTopLeftSingularVector(InputToLayer, topRightSingularVector):
    v = topRightSingularVector.to(InputToLayer)
    v_hat = v / v.norm()
    InputToLayer = _drop_batch_dim_if_present(InputToLayer)
    h_hat = InputToLayer / InputToLayer.norm(dim=-1, keepdim=True)
    dots = h_hat @ v_hat
    dots = dots.squeeze(0)
    mean_abs_value = dots.abs().mean().item()
    return mean_abs_value


def getMeanAlignmentWithAttentionHeadTopRightSingularVector(InputToLayer, topRightSingularVector):
    #print("InputToLayer.shape", InputToLayer.shape)
    H = _drop_batch_dim_if_present(InputToLayer)          # (N, d_model)
    V = topRightSingularVector   # (num_heads, k, d_model)
    V = V.to(H)
    #print("H.shape", H.shape)
    #print("V.shape", V.shape)
    H_hat = F.normalize(H, dim=1)        # (N, d_model)
    V_hat = F.normalize(V, dim=2)        # (num_heads, k, d_model)


    #print("H_hat.shape", H_hat.shape)
    #print("V_hat.shape", V_hat.shape)

    coeffs = torch.einsum('nd,hkd->hnk', H_hat, V_hat) # this gave me the dot product between "all the bottom k singular vectors from all the heads on the weight matrix", and all the input tokens. Now I have so many dot product values (num_heads x N) number of dot prducts executed and values stored.

    #print("coeffs.shape", coeffs.shape)
    #now I will perform l2 norm of the dot products corresponding to all the nottom k singular vectors. That is nothing but squaring those singular vectors and adding. This equivalent to l2 norm , squaring,  adding, square rooting and then again squaring
    energy = (coeffs ** 2).sum(dim=2) # right now I have per-token, per-head subspace energy.
    mean_energy_per_head = energy.mean(dim=1)  # (num_heads,)
    mean_energy_all = mean_energy_per_head.mean().item()
    #dots = H_hat @ V_hat.T               # (N, num_heads)
    #mean_abs_value = dots.abs().mean().item()

    # MODIFIED: return the raw (un-reduced) coeffs (shape h,n,k) instead of
    # coeffs.mean(dim=1). Same reasoning as above: we need the pre-reduction
    # tensor to compute an L2 difference against another coeffs tensor first.
    # NOTE: this helper is fully generic in num_heads (it just reads V's own
    # shape), so it works unchanged for Qwen's vision heads (MHA, 16 heads)
    # AND for the language-model query heads (28) as well as the GQA
    # key/value heads (4) -- no modification needed here.
    return mean_energy_all, coeffs


def getMeanAlignmentWithAttentionHeadTopLeftSingularVector(OutputOfLayer, num_headsT, topLeftSingularVector):

    H = _drop_batch_dim_if_present(OutputOfLayer)          # (N, d_model)
    V = topLeftSingularVector   # (num_heads, d_model)
    V = V.to(H)
    H_hat = F.normalize(H, dim=1)        # (N, d_model)
    V_hat = F.normalize(V, dim=1)        # (num_heads, d_model)
    #print()

    H_hat = H_hat.view(H_hat.shape[0], num_headsT, -1)
    #print("after")
    #print("H_hat.shape", H_hat.shape)
    #print("V_hat.shape", V_hat.shape)
    dots = H_hat @ V_hat.T               # (N, num_heads)
    mean_abs_value = dots.abs().mean().item()

    return mean_abs_value


def getMeanAlignmentWithLanAttentionHeadTopRightSingularVector(InputToLayer, topRightSingularVector):
    #print("InputToLayer.shape", InputToLayer.shape)
    H = _drop_batch_dim_if_present(InputToLayer)          # (N, d_model)
    V = topRightSingularVector   # (num_heads, d_model)
    V = V.to(H)
    H_hat = F.normalize(H, dim=1)        # (N, d_model)
    V_hat = F.normalize(V, dim=1)        # (num_heads, d_model)
    #print("V_hat.shape", V_hat.shape)
    #print("H_hat.shape", H_hat.shape)
    dots = H_hat @ V_hat.T               # (N, num_heads)
    mean_abs_value = dots.abs().mean().item()

    return mean_abs_value


# ----------------------------------------------------------------------------------------------------------------------------------------------------------
# MODIFIED vs Qwen: getters for the ShareGPT4V modules (names taken from
# sharegpt/model_parameters.txt):
#   vision : model.vision_tower.vision_tower.vision_model.encoder.layers[i]   (CLIP, 24 layers)
#   proj   : model.mm_projector  = Sequential(Linear(1024,4096), GELU, Linear(4096,4096))
#   lan    : model.layers[i]                                                 (LLaMA, 32 layers)
# ----------------------------------------------------------------------------------------------------------------------------------------------------------
def get_vision_module_and_blocks(model):
    vt = model.get_vision_tower()
    if hasattr(vt, "vision_tower") and hasattr(vt.vision_tower, "vision_model"):
        return vt.vision_tower, vt.vision_tower.vision_model.encoder.layers
    else:
        raise RuntimeError("Could not find ShareGPT4V vision tower encoder layers.")


def get_language_module_and_layers(model):
    if hasattr(model, "get_model") and hasattr(model.get_model(), "layers"):
        return model.get_model(), model.get_model().layers
    elif hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model, model.model.layers
    else:
        raise RuntimeError("Could not find ShareGPT4V language-model layers.")


def get_mm_projector(model):
    if hasattr(model, "get_model") and hasattr(model.get_model(), "mm_projector"):
        return model.get_model().mm_projector
    elif hasattr(model, "model") and hasattr(model.model, "mm_projector"):
        return model.model.mm_projector
    else:
        raise RuntimeError("Could not find ShareGPT4V mm_projector.")


def _resolve_vision_config(model):
    # CLIPVisionConfig of the wrapped transformers CLIPVisionModel
    vision_module, _ = get_vision_module_and_blocks(model)
    return vision_module.config


def _resolve_text_config(model):
    cfg = model.config
    return getattr(cfg, "text_config", cfg)


#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
qry0_inputs = {}
def qry0_pre_hook(module, inputs):
    qry0_inputs["qry0_in"] = inputs[0]
qry0_outputs = {}
def qry0_forward_hook(module, inputs, output):
    qry0_outputs["qry0_out"] = output
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

key0_inputs = {}
def key0_pre_hook(module, inputs):
    key0_inputs["key0_in"] = inputs[0]
key0_outputs = {}
def key0_forward_hook(module, inputs, output):
    key0_outputs["key0_out"] = output

#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
val0_inputs = {}
def val0_pre_hook(module, inputs):
    val0_inputs["val0_in"] = inputs[0]
val0_outputs = {}
def val0_forward_hook(module, inputs, output):
    val0_outputs["val0_out"] = output
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

visOutProj_inputs = {}
def visOutProj_pre_hook(module, inputs):
    visOutProj_inputs["visOutProj_in"] = inputs[0]
visOutProj_outputs = {}
def visOutProj_forward_hook(module, inputs, output):
    visOutProj_outputs["visOutProj_out"] = output
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

# MODIFIED vs Qwen: ShareGPT4V's CLIP vision MLP is a 2-layer FC (fc1/fc2),
# not Qwen's 3-projection SwiGLU (gate/up/down). visGate/visUp/visDown hooks
# are therefore replaced by visFC1 / visFC2.
visFC1_inputs = {}
def visFC1_pre_hook(module, inputs):
    visFC1_inputs["visFC1_in"] = inputs[0]
visFC1_outputs = {}
def visFC1_forward_hook(module, inputs, output):
    visFC1_outputs["visFC1_out"] = output
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
visFC2_inputs = {}
def visFC2_pre_hook(module, inputs):
    visFC2_inputs["visFC2_in"] = inputs[0]
visFC2_outputs = {}
def visFC2_forward_hook(module, inputs, output):
    visFC2_outputs["visFC2_out"] = output
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

MulModProj_inputs = {}
def MulModProj_pre_hook(module, inputs):
    MulModProj_inputs["MulModProj_in"] = inputs[0]
MulModProj_outputs = {}
def MulModProj_forward_hook(module, inputs, output):
    MulModProj_outputs["MulModProj_out"] = output
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
qryLan_inputs = {}
def qryLan_pre_hook(module, inputs):
    qryLan_inputs["qryLan_in"] = inputs[0]
qryLan_outputs = {}
def qryLan_forward_hook(module, inputs, output):
    qryLan_outputs["qryLan_out"] = output
#----------------------------------------------------------------------------------------

#----------------------------------------------------------------------------------------
keyLan_inputs = {}
def keyLan_pre_hook(module, inputs):
    keyLan_inputs["keyLan_in"] = inputs[0]
keyLan_outputs = {}
def keyLan_forward_hook(module, inputs, output):
    keyLan_outputs["keyLan_out"] = output
#----------------------------------------------------------------------------------------

#----------------------------------------------------------------------------------------
valLan_inputs = {}
def valLan_pre_hook(module, inputs):
    valLan_inputs["valLan_in"] = inputs[0]
valLan_outputs = {}
def valLan_forward_hook(module, inputs, output):
    valLan_outputs["valLan_out"] = output
#----------------------------------------------------------------------------------------

GateLayerInputs = {}
def gate_proj_pre_hook(module, inputs):
    GateLayerInputs["gate_in"] = inputs[0]
GateLayerOutputs = {}
def gate_proj_forward_hook(module, inputs, output):
    GateLayerOutputs["gate_out"] = output
#----------------------------------------------------------------------------------------
UpLayerInputs = {}
def up_proj_pre_hook(module, inputs):
    UpLayerInputs["up_in"] = inputs[0]
UpLayerOutputs = {}
def up_proj_forward_hook(module, inputs, output):
    UpLayerOutputs["up_out"] = output
#----------------------------------------------------------------------------------------

DownLayer_inputs = {}
def down_proj_pre_hook(module, inputs):
    DownLayer_inputs["down_in"] = inputs[0]
DownLayer_outputs = {}
def down_proj_forward_hook(module, inputs, output):
    DownLayer_outputs["down_out"] = output

#----------------------------------------------------------------------------------------

def debug_hook(module, inputs, output):
    print("HOOKED:", module)
    if torch.is_tensor(output):
        print("output.shape:", output.shape)
    else:
        print("output type:", type(output))

# ----------------------------
# ORIGINAL-SPACE Adam attack (here: single forward pass against a *loaded*
# perturbation -- this file is a post-attack examiner, not a trainer)
# ----------------------------
def adam_attack_original_space(
    model,
    image_processor,        # MODIFIED vs Qwen: CLIP image processor instead of Qwen processor
    template_inputs,
    x_orig01,               # (1,3,H0,W0) in [0,1]
    attck_type: str,
    num_steps: int,
    lr: float,
    epsilon: float,         # L_inf bound in ORIGINAL pixel space [0,1]
    device,
    #save_conv_path: str,
    AttackStartLayer: int,
    numLayerstAtAtime: int,
    allTopRightSingularVectors,
    best_delta,
    image_aspect_ratio: str = "pad",   # ADDED vs Qwen: ShareGPT4V pads to square
):

    x_orig01 = x_orig01.detach().to(device)


    delta = best_delta
    delta.requires_grad_(True)


    best_delta = delta.detach().clone()

    model.eval()
    model_dtype = next(model.parameters()).dtype

    with torch.no_grad():
        pv_clean_fixed = sharegpt_preprocess_differentiable(x_orig01, image_processor, image_aspect_ratio, target_dtype=model_dtype)

        clean_inputs = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in template_inputs.items()}
        clean_inputs["images"] = pv_clean_fixed
        clean_inputs["labels"] = template_inputs["input_ids"]
        clean_inputs["use_cache"] = False
        outputsN = model(**clean_inputs, output_hidden_states=True, return_dict=True)
        hiddStateLen = len(outputsN.hidden_states)
        #print(" Number of hidden states is: ", hiddStateLen)

        startPos = AttackStartLayer
        endPos = startPos + numLayerstAtAtime
        #print("endPos", endPos)
        #print("startPos", startPos)
        if endPos > hiddStateLen:
            raise ValueError(
                f"endPos ({endPos}) exceeds number of hidden states ({hiddStateLen})"
            )

        #----------------------attention head hyper parameters extraction------------------------
        # MODIFIED vs Qwen: CLIP vision config uses num_attention_heads (16)
        # and separate q/k/v Linears; LLaMA-7B language model is plain MHA
        # (num_key_value_heads == num_attention_heads == 32).
        vision_module, vision_blocks = get_vision_module_and_blocks(model)
        vision_cfg = _resolve_vision_config(model)
        text_cfg = _resolve_text_config(model)

        num_heads = getattr(vision_cfg, "num_attention_heads", 16)
        d_model = getattr(vision_cfg, "hidden_size", vision_blocks[0].self_attn.q_proj.weight.shape[1])
        d_head = d_model // num_heads
        #----------------------attention head hyper parameters extraction------------------------

        d_modelT = getattr(text_cfg, "hidden_size")
        num_headsT = getattr(text_cfg, "num_attention_heads")
        num_kv_headsT = getattr(text_cfg, "num_key_value_heads", num_headsT) or num_headsT


    adv_inputs = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in template_inputs.items()}
    adv_inputs["labels"] = template_inputs["input_ids"]
    adv_inputs["use_cache"] = False
    RightSingularInputAlignmentWhole = []
    LeftSingularOutputStepAlignmentWhole = []
    #for step in range(1):



    x_adv01 = (x_orig01 + delta).clamp(0.0, 1.0)
    x_adv01 = torch.max(torch.min(x_adv01, x_orig01 + epsilon), x_orig01 - epsilon).clamp(0.0, 1.0)

    # preprocess adv (must be differentiable)
    pv_adv = sharegpt_preprocess_differentiable(x_adv01, image_processor, image_aspect_ratio, target_dtype=model_dtype)

    adv_inputs["images"] = pv_adv

    outputs = model(**adv_inputs, output_hidden_states=True, return_dict=True)


    #if step%20==0:
    RightSingularInputAlignment = []
    LeftSingularOutputStepAlignment = []
    AlignmentDistributions = []
    with torch.no_grad():

        InputToLayer = qry0_inputs.get("qry0_in")
        qry0_in_MAE, ProjDistrib = getMeanAlignmentWithAttentionHeadTopRightSingularVector(InputToLayer, allTopRightSingularVectors[0])
        #print("qry0_in_MAE", qry0_in_MAE)
        #OutputOfLayer = qry0_outputs.get("qry0_out")
        #qry0_out_AME = getMeanAlignmentWithAttentionHeadTopLeftSingularVector(OutputOfLayer, num_heads, allTopRightSingularVectors[1])
        #print("qry0_in  qry0_out", qry0_in_MAE, qry0_out_AME)
        RightSingularInputAlignment.append(qry0_in_MAE)
        AlignmentDistributions.append(ProjDistrib)

        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

        InputToLayer = key0_inputs.get("key0_in")
        key0_in_MAE, ProjDistrib = getMeanAlignmentWithAttentionHeadTopRightSingularVector(InputToLayer, allTopRightSingularVectors[2])
        #OutputOfLayer = key0_outputs.get("key0_out")
        #key0_out_MAE = getMeanAlignmentWithAttentionHeadTopLeftSingularVector(OutputOfLayer, num_heads, allTopRightSingularVectors[3])
        #print("key0_in_MAE, key0_out_MAE", key0_in_MAE, key0_out_MAE)
        RightSingularInputAlignment.append(key0_in_MAE)
        AlignmentDistributions.append(ProjDistrib)

        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

        InputToLayer = val0_inputs.get("val0_in")
        val0_in_MAE, ProjDistrib = getMeanAlignmentWithAttentionHeadTopRightSingularVector(InputToLayer, allTopRightSingularVectors[4])
        #OutputOfLayer = val0_outputs.get("val0_out")
        #val0_out_MAE = getMeanAlignmentWithAttentionHeadTopLeftSingularVector(OutputOfLayer, num_heads, allTopRightSingularVectors[5])
        #print("val0_in_MAE, val0_out_MAE", val0_in_MAE, val0_out_MAE)
        RightSingularInputAlignment.append(val0_in_MAE)
        AlignmentDistributions.append(ProjDistrib)

        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

        InputToLayer = visOutProj_inputs.get("visOutProj_in")
        visOutProj_in_MAE, ProjDistrib = getMeanAlignmentWithTopRightSingularVector(InputToLayer, allTopRightSingularVectors[6])
        #OutputOfLayer = visOutProj_outputs.get("visOutProj_out")
        #visOutProj_out_MAE = getMeanAlignmentWithTopLeftSingularVector(OutputOfLayer, allTopRightSingularVectors[7])
        #print("visOutProj_in_MAE, visOutProj_out_MAE", visOutProj_in_MAE ,visOutProj_out_MAE)
        RightSingularInputAlignment.append(visOutProj_in_MAE)
        AlignmentDistributions.append(ProjDistrib)

        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

        # MODIFIED vs Qwen: visGate/visUp/visDown -> visFC1/visFC2 (CLIP 2-layer MLP)
        InputToLayer = visFC1_inputs.get("visFC1_in")
        visFC1_in_MAE, ProjDistrib = getMeanAlignmentWithTopRightSingularVector(InputToLayer, allTopRightSingularVectors[8])
        RightSingularInputAlignment.append(visFC1_in_MAE)
        AlignmentDistributions.append(ProjDistrib)

        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

        InputToLayer = visFC2_inputs.get("visFC2_in")
        visFC2_in_MAE, ProjDistrib = getMeanAlignmentWithTopRightSingularVector(InputToLayer, allTopRightSingularVectors[10])
        RightSingularInputAlignment.append(visFC2_in_MAE)
        AlignmentDistributions.append(ProjDistrib)
        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

        InputToLayer = MulModProj_inputs.get("MulModProj_in")
        MulModProj_in_MAE, ProjDistrib = getMeanAlignmentWithTopRightSingularVector(InputToLayer, allTopRightSingularVectors[12])
        #OutputOfLayer = MulModProj_outputs.get("MulModProj_out")
        #MulModProj_out_MAE = getMeanAlignmentWithTopLeftSingularVector(OutputOfLayer, allTopRightSingularVectors[15])
        #print("MulModProj_in_MAE MulModProj_out_MAE", MulModProj_in_MAE, MulModProj_out_MAE)
        RightSingularInputAlignment.append(MulModProj_in_MAE)
        AlignmentDistributions.append(ProjDistrib)
        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
        InputToLayer = qryLan_inputs.get("qryLan_in")
        qryLan_in_MAE, ProjDistrib = getMeanAlignmentWithAttentionHeadTopRightSingularVector(InputToLayer, allTopRightSingularVectors[14])
        #OutputOfLayer = qryLan_outputs.get("qryLan_out")
        #qryLan_out_MAE = getMeanAlignmentWithAttentionHeadTopLeftSingularVector(OutputOfLayer, num_headsT, allTopRightSingularVectors[17])
        #print("qryLan_in_MAE qryLan_out_MAE", qryLan_in_MAE, qryLan_out_MAE)
        RightSingularInputAlignment.append(qryLan_in_MAE)
        AlignmentDistributions.append(ProjDistrib)
        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
        InputToLayer = keyLan_inputs.get("keyLan_in")
        keyLan_in_MAE, ProjDistrib = getMeanAlignmentWithAttentionHeadTopRightSingularVector(InputToLayer, allTopRightSingularVectors[16])
        #OutputOfLayer = keyLan_outputs.get("keyLan_out")
        #keyLan_out_MAE = getMeanAlignmentWithAttentionHeadTopLeftSingularVector(OutputOfLayer, num_kv_headsT, allTopRightSingularVectors[19])
        #print("keyLan_in_MAE keyLan_out_MAE", keyLan_in_MAE, keyLan_out_MAE)
        RightSingularInputAlignment.append(keyLan_in_MAE)
        AlignmentDistributions.append(ProjDistrib)

        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
        InputToLayer = valLan_inputs.get("valLan_in")
        valLan_in_MAE, ProjDistrib = getMeanAlignmentWithAttentionHeadTopRightSingularVector(InputToLayer, allTopRightSingularVectors[18])
        #OutputOfLayer = valLan_outputs.get("valLan_out")
        #valLan_out_MAE = getMeanAlignmentWithAttentionHeadTopLeftSingularVector(OutputOfLayer, num_kv_headsT, allTopRightSingularVectors[21])
        #print(" valLan_in_MAE,  valLan_out_MAE ", valLan_in_MAE,  valLan_out_MAE)
        RightSingularInputAlignment.append(valLan_in_MAE)
        AlignmentDistributions.append(ProjDistrib)

        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
        InputToLayer = GateLayerInputs.get("gate_in")
        gate_in_MAE, ProjDistrib = getMeanAlignmentWithTopRightSingularVector(InputToLayer, allTopRightSingularVectors[20])
        #OutputOfLayer = GateLayerOutputs.get("gate_out")
        #gate_out_MAE = getMeanAlignmentWithTopLeftSingularVector(OutputOfLayer, allTopRightSingularVectors[23])
        #print("gate_in_MAE, gate_out_MAE", gate_in_MAE, gate_out_MAE)
        RightSingularInputAlignment.append(gate_in_MAE)
        AlignmentDistributions.append(ProjDistrib)

        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
        InputToLayer = UpLayerInputs.get("up_in")
        up_in_MAE, ProjDistrib = getMeanAlignmentWithTopRightSingularVector(InputToLayer, allTopRightSingularVectors[22])
        #OutputOfLayer = UpLayerOutputs.get("up_out")
        #up_out_MAE = getMeanAlignmentWithTopLeftSingularVector(OutputOfLayer, allTopRightSingularVectors[25])
        #print("up_out, up_out_MAE", up_in_MAE, up_out_MAE)
        RightSingularInputAlignment.append(up_in_MAE)
        AlignmentDistributions.append(ProjDistrib)

        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
        #------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

        InputToLayer = DownLayer_inputs.get("down_in")
        down_in_MAE, ProjDistrib = getMeanAlignmentWithTopRightSingularVector(InputToLayer, allTopRightSingularVectors[24])
        #OutputOfLayer = DownLayer_outputs.get("down_out")
        #down_out_MAE = getMeanAlignmentWithTopLeftSingularVector(OutputOfLayer, allTopRightSingularVectors[27])
        #print("down_in_MAE down_out_MAE", down_in_MAE, down_out_MAE)
        RightSingularInputAlignment.append(down_in_MAE)
        AlignmentDistributions.append(ProjDistrib)


    RightSingularInputAlignment = np.array(RightSingularInputAlignment)

    #print("len(AlignmentDistributions)", len(AlignmentDistributions))

    FlattenedAlignmentDistributions = []
    for i in range(len(AlignmentDistributions)):
        #print("AlignmentDistributions[i].shape", AlignmentDistributions[i].flatten().shape)
        # MODIFIED: kept un-flattened (raw coeffs, shape (N,k) or (h,n,k)) instead
        # of AlignmentDistributions[i].flatten(). We need the original
        # (pre-reduction) shape at the call site to compute an L2 difference
        # against another adversary's coeffs BEFORE doing the token-wise
        # averaging that used to happen inside the helper functions above.
        FlattenedAlignmentDistributions.append(AlignmentDistributions[i])
    #RightSingularInputAlignmentWhole.append(RightSingularInputAlignment)


    with torch.no_grad():
        x_adv01_final = (x_orig01 + best_delta).clamp(0.0, 1.0)
        x_adv01_final = torch.max(torch.min(x_adv01_final, x_orig01 + epsilon), x_orig01 - epsilon).clamp(0.0, 1.0)

    #print("len(RightSingularInputAlignment)", len(RightSingularInputAlignment))
    #print("RightSingularInputAlignment", RightSingularInputAlignment)
    return x_adv01_final, best_delta, RightSingularInputAlignment, FlattenedAlignmentDistributions


# ----------------------------
# MAIN
# ----------------------------
def main():
    parser = argparse.ArgumentParser(description="ShareGPT4V-7B ORIGINAL-image-space adversarial attack (no squeeze)")
    parser.add_argument("--attck_type", type=str, default="bsa",
                        help="bsa | bsa_flat | bsa_flat_lan | bsa_flat_vis")
    parser.add_argument("--desired_norm_l_inf", type=float, default=0.03,
                        help="epsilon L_inf in ORIGINAL pixel space [0..1]. Try 0.01~0.08")
    parser.add_argument("--learningRate", type=float, default=1e-3,
                        help="Adam learning rate")
    parser.add_argument("--num_steps", type=int, default=2000,
                        help="Number of Adam steps")
    #parser.add_argument("--attackSample", type=str, default="nature",
                    #help="which sample")
    parser.add_argument("--AttackStartLayer", type=int, default=0,
                        help="From which layer do you start attack")
    parser.add_argument("--numLayerstAtAtime", type=int, default=2,
                        help="Number of layers taken at a time to attack")

    parser.add_argument("--VisionLayerTrack", type=int, default=2,
                        help="whcih vision layer you want to talk")
    parser.add_argument("--LanLayerTrack", type=int, default=2,
                        help="whcih language layer you want to talk")
    parser.add_argument("--kthSingVec", type=int, default=0,
                    help="Amonhg the k singular vectors which one do you wanty")
    parser.add_argument("--attackMode", type=str, default="lan",
                    help="Which layer were attacked vis or lan")



    args = parser.parse_args()

    attck_type = args.attck_type
    epsilon = float(args.desired_norm_l_inf)
    lr = float(args.learningRate)
    num_steps = int(args.num_steps)
    #attackSample = str(args.attackSample)
    AttackStartLayer = int(args.AttackStartLayer)
    numLayerstAtAtime = int(args.numLayerstAtAtime)

    VisionLayerTrack = int(args.VisionLayerTrack)
    LanLayerTrack = int(args.LanLayerTrack)

    kthSingVec = int(args.kthSingVec)
    attackMode = str(args.attackMode)


    MODEL_PATH = "Lin-Chen/ShareGPT4V-7B"  # or "./checkpoints/ShareGPT4V-7B" if downloaded locally (same as sharegptAttackBSA.py)
    QUESTION = "What is shown in this image?"
    MAX_NEW_TOKENS = 128

    # MODIFIED vs Qwen: data / attack locations used by sharegpt/sharegptAttackBSA.py
    IMAGE_DIR = "/home/luser/interpretAttacks/llava_attack/dataSamplesForQuant"
    ATTACK_ROOT = "/home/luser/interpretAttacks/ShareGPT4V"


    #attackMode = "lan"
    #attackMode = "vis"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    # MODIFIED vs Qwen: load tokenizer + model + image_processor exactly like
    # sharegptAttackBSA.py (ShareGPT4V is loaded in fp16 by the builder).
    disable_torch_init()

    print("Loading tokenizer + model + image_processor...")
    model_name = get_model_name_from_path(MODEL_PATH)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=MODEL_PATH,
        model_base=None,
        model_name=model_name,
        device=device.type,
    )
    model.eval()
    model.config.use_cache = False

    image_aspect_ratio = getattr(model.config, "image_aspect_ratio", "pad")

    #----------------------attention head hyper parameters extraction------------------------
    vision_module, vision_blocks = get_vision_module_and_blocks(model)
    language_module, language_layers = get_language_module_and_layers(model)

    vision_cfg = _resolve_vision_config(model)
    text_cfg = _resolve_text_config(model)

    num_heads = getattr(vision_cfg, "num_attention_heads", 16)
    d_model = getattr(vision_cfg, "hidden_size", vision_blocks[0].self_attn.q_proj.weight.shape[1])
    d_head = d_model // num_heads
    #----------------------attention head hyper parameters extraction------------------------


    def getTopRightSingularVector(down_proj):
        if kthSingVec<0:
            return torch.linalg.svd(down_proj.weight.to(torch.float32))[2][:]
        else:
            return torch.linalg.svd(down_proj.weight.to(torch.float32))[2][:]

    def getTopLeftSingularVector(down_proj):
        if kthSingVec<0:
            return torch.linalg.svd(down_proj.weight.to(torch.float32))[0][:]
        else:
            return torch.linalg.svd(down_proj.weight.to(torch.float32))[0][:]

    # MODIFIED vs Qwen: ShareGPT4V's vision-to-language mm_projector is a plain
    # nn.Sequential(Linear, GELU, Linear). mm_projector[2] is a standard
    # nn.Linear, so we hook and SVD it exactly like fc1/fc2/gate/up/down.

    def getTopRightSingularVectorForAttentioHeads(qryParam):
        param = qryParam.weight.to(torch.float32)
        param_heads = param.view(num_heads, d_head, d_model)
        query_vh_per_head = []
        for h in range(num_heads):
            Wh = param_heads[h]
            U, S, Vh = torch.linalg.svd(Wh.to(torch.float32) )
            if kthSingVec<0:
                query_vh_per_head.append(Vh[:])
            else:
                query_vh_per_head.append(Vh[:])
        query_vh_per_head = torch.stack(query_vh_per_head, 0)
        return query_vh_per_head


    def getTopLeftSingularVectorForAttentioHeads(qryParam):
        param = qryParam.weight.to(torch.float32)
        param_heads = param.view(num_heads, d_head, d_model)
        query_vh_per_head = []
        for h in range(num_heads):
            Wh = param_heads[h]
            U, S, Vh = torch.linalg.svd(Wh.to(torch.float32) )
            if kthSingVec<0:
                query_vh_per_head.append(U[:])
            else:
                query_vh_per_head.append(U[:])
        query_vh_per_head = torch.stack(query_vh_per_head, 0)
        return query_vh_per_head

    # MODIFIED vs Qwen: CLIP (ShareGPT4V) vision attention has SEPARATE
    # q_proj/k_proj/v_proj Linears (each (d_model, d_model)), so the Qwen
    # fused-qkv slicing helpers are not needed; the per-head
    # getTopRightSingularVectorForAttentioHeads/Left above are used directly.

    d_modelT = getattr(text_cfg, "hidden_size")
    num_headsT = getattr(text_cfg, "num_attention_heads")
    # ShareGPT4V-7B's LLaMA/Vicuna language model is plain MHA, so
    # num_kv_headsT == num_headsT (32). Kept separate for structural parity.
    num_kv_headsT = getattr(text_cfg, "num_key_value_heads", num_headsT) or num_headsT

    #print("num_headsT", num_headsT)
    def getTopRightSingularVectorForLanAttentioHeads(qryParam, num_heads_local):
        param = qryParam.weight.to(torch.float32)
        d_headT = param.shape[0] // num_heads_local
        param_heads = param.view(num_heads_local, d_headT, d_modelT)
        query_vh_per_head = []
        for h in range(num_heads_local):
            Wh = param_heads[h]
            U, S, Vh = torch.linalg.svd(Wh.to(torch.float32) )
            if kthSingVec<0:
                query_vh_per_head.append(Vh[:])
            else:
                query_vh_per_head.append(Vh[:])
        query_vh_per_head = torch.stack(query_vh_per_head, 0)
        return query_vh_per_head

    def getTopLeftSingularVectorForLanAttentioHeads(qryParam, num_heads_local):
        param = qryParam.weight.to(torch.float32)
        d_headT = param.shape[0] // num_heads_local
        param_heads = param.view(num_heads_local, d_headT, d_modelT)
        query_vh_per_head = []
        for h in range(num_heads_local):
            Wh = param_heads[h]
            U, S, Vh = torch.linalg.svd(Wh.to(torch.float32) )
            if kthSingVec<0:
                query_vh_per_head.append(U[:])
            else:
                query_vh_per_head.append(U[:])
        query_vh_per_head = torch.stack(query_vh_per_head, 0)
        return query_vh_per_head


    with torch.no_grad():

        # ------- vision hooks begin ----------------
        # MODIFIED vs Qwen: CLIP has separate q_proj/k_proj/v_proj Linears.
        qryParam = vision_blocks[VisionLayerTrack].self_attn.q_proj
        hook_handle = qryParam.register_forward_pre_hook(qry0_pre_hook)
        hook_handle = qryParam.register_forward_hook(qry0_forward_hook)
        #------------------------------------------------------------------------------------------------------------
        #------------------------------------------------------------------------------------------------------------
        keyParam = vision_blocks[VisionLayerTrack].self_attn.k_proj
        hook_handle = keyParam.register_forward_pre_hook(key0_pre_hook)
        hook_handle = keyParam.register_forward_hook(key0_forward_hook)
        #------------------------------------------------------------------------------------------------------------
        #------------------------------------------------------------------------------------------------------------
        valParam = vision_blocks[VisionLayerTrack].self_attn.v_proj
        hook_handle = valParam.register_forward_pre_hook(val0_pre_hook)
        hook_handle = valParam.register_forward_hook(val0_forward_hook)
        #------------------------------------------------------------------------------------------------------------
        #------------------------------------------------------------------------------------------------------------

        visOutProjParam = vision_blocks[VisionLayerTrack].self_attn.out_proj
        hook_handle = visOutProjParam.register_forward_pre_hook(visOutProj_pre_hook)
        hook_handle = visOutProjParam.register_forward_hook(visOutProj_forward_hook)

        #------------------------------------------------------------------------------------------------------------
        #------------------------------------------------------------------------------------------------------------

        # MODIFIED vs Qwen: visGate/visUp/visDown -> visFC1/visFC2 (CLIP MLP)
        visFC1Param = vision_blocks[VisionLayerTrack].mlp.fc1
        hook_handle = visFC1Param.register_forward_pre_hook(visFC1_pre_hook)
        hook_handle = visFC1Param.register_forward_hook(visFC1_forward_hook)
        #------------------------------------------------------------------------------------------------------------
        #------------------------------------------------------------------------------------------------------------

        visFC2Param = vision_blocks[VisionLayerTrack].mlp.fc2
        hook_handle = visFC2Param.register_forward_pre_hook(visFC2_pre_hook)
        hook_handle = visFC2Param.register_forward_hook(visFC2_forward_hook)

        #------------------------------------------------------------------------------------------------------------
        #------------------------------------------------------------------------------------------------------------

        #------------ vision-to-language mm_projector hook (hook the final Linear
        # inside mm_projector so the captured input dim matches its weight) -----
        MulModProjParam = get_mm_projector(model)[2]
        hook_handle = MulModProjParam.register_forward_pre_hook(MulModProj_pre_hook)
        hook_handle = MulModProjParam.register_forward_hook(MulModProj_forward_hook)
        # ------- language hooks begin ----------------

        qryLanParam = language_layers[LanLayerTrack].self_attn.q_proj
        hook_handle = qryLanParam.register_forward_pre_hook(qryLan_pre_hook)
        hook_handle = qryLanParam.register_forward_hook(qryLan_forward_hook)


        keyLanParam = language_layers[LanLayerTrack].self_attn.k_proj
        hook_handle = keyLanParam.register_forward_pre_hook(keyLan_pre_hook)
        hook_handle = keyLanParam.register_forward_hook(keyLan_forward_hook)

        valLanParam = language_layers[LanLayerTrack].self_attn.v_proj
        hook_handle = valLanParam.register_forward_pre_hook(valLan_pre_hook)
        hook_handle = valLanParam.register_forward_hook(valLan_forward_hook)


        gate_proj = language_layers[LanLayerTrack].mlp.gate_proj # layer 0 doing great
        hook_handle = gate_proj.register_forward_pre_hook(gate_proj_pre_hook)
        hook_handle = gate_proj.register_forward_hook(gate_proj_forward_hook)

        up_proj = language_layers[LanLayerTrack].mlp.up_proj # layer 0 doing great
        hook_handle = up_proj.register_forward_pre_hook(up_proj_pre_hook)
        hook_handle = up_proj.register_forward_hook(up_proj_forward_hook)


        down_proj = language_layers[LanLayerTrack].mlp.down_proj # layer 0 doing great
        hook_handle = down_proj.register_forward_pre_hook(down_proj_pre_hook)
        hook_handle = down_proj.register_forward_hook(down_proj_forward_hook)

        allTopRightSingularVectors = [getTopRightSingularVectorForAttentioHeads(qryParam),
                                      getTopLeftSingularVectorForAttentioHeads(qryParam),

                                      getTopRightSingularVectorForAttentioHeads(keyParam),
                                      getTopLeftSingularVectorForAttentioHeads(keyParam),

                                      getTopRightSingularVectorForAttentioHeads(valParam),
                                      getTopLeftSingularVectorForAttentioHeads(valParam),

                                      getTopRightSingularVector(visOutProjParam),
                                      getTopLeftSingularVector(visOutProjParam),

                                      getTopRightSingularVector(visFC1Param),
                                      getTopLeftSingularVector(visFC1Param),

                                      getTopRightSingularVector(visFC2Param),
                                      getTopLeftSingularVector(visFC2Param),

                                      getTopRightSingularVector(MulModProjParam),
                                      getTopLeftSingularVector(MulModProjParam),

                                      getTopRightSingularVectorForLanAttentioHeads(qryLanParam, num_headsT),
                                      getTopLeftSingularVectorForLanAttentioHeads(qryLanParam, num_headsT),

                                      getTopRightSingularVectorForLanAttentioHeads(keyLanParam, num_kv_headsT),
                                      getTopLeftSingularVectorForLanAttentioHeads(keyLanParam, num_kv_headsT),

                                      getTopRightSingularVectorForLanAttentioHeads(valLanParam, num_kv_headsT),
                                      getTopLeftSingularVectorForLanAttentioHeads(valLanParam, num_kv_headsT),

                                      getTopRightSingularVector(gate_proj),
                                      getTopLeftSingularVector(gate_proj),

                                      getTopRightSingularVector(up_proj),
                                      getTopLeftSingularVector(up_proj),

                                      getTopRightSingularVector(down_proj),
                                      getTopLeftSingularVector(down_proj)]

    # ---------------- hook ----------------------

    # Load original image (keep original resolution)
    '''point_labels = [
    "query proj\n(vis)", "key proj\n(vis)", "value proj\n(vis)", "att output\nproj (vis)",
    "MLP gate\n(vis)", "MLP up\n(vis)", "MLP down\n(vis)", "Vis-to-lan\nproj", "query proj\n(lan)",
    "key proj\n(lan)", "value proj\n(lan)", "MLP gate\nproj(lan)", "MLP up\nproj (lan)",
    "MLP down\nproj (lan)"
    ]'''

    # MODIFIED vs Qwen: CLIP vision MLP has fc1/fc2 only (no up proj), so
    # there are 6 vision points + 1 vis-to-lan projector + 6 language points.
    point_labels = [
    "query proj", "key proj", "value proj", "att output\nproj",
    "MLP fc1\n(vis)", "MLP fc2\n(vis)", "Vis-to-lan\nproj", "query proj\n",
    "key proj\n", "value proj\n", "MLP gate\nproj", "MLP up\nproj",
    "MLP down\nproj"
    ]


    if attackMode == "vis":
        # MODIFIED vs Qwen: ShareGPT4V's vision side has 7 tracked points
        # (no visUp), so we drop the last one (the vis-to-lan projector,
        # which is layer-independent) leaving the first 6.
        point_labels = point_labels[:6]
    else:
        # MODIFIED vs Qwen: language items start at index 7 (was 8).
        point_labels = point_labels[7:]

    PostAttackAlignments = []
    PreAttackAlignments = []
    AlignmnetIncreases = []
    NumSamplesConsidered = 101
    AggregationOverFlattenedAlignmentDistributionsOriginal = []
    AggregationFlattenedAlignmentDistributionsAdversary = []
    for attackSample in range(1,NumSamplesConsidered):
        #attackSample = 1
        # MODIFIED vs Qwen: same dataset directory / filename convention
        # used by sharegpt/sharegptAttackBSA.py, so we load the exact
        # same original images the perturbations were trained against.
        IMAGE_PATH = f"{IMAGE_DIR}/{attackSample}.JPEG"


        pil = Image.open(IMAGE_PATH).convert("RGB")
        x_orig01 = pil_to_tensor01(pil).to(device)

        # Build template inputs ONCE (inserts image tokens in input_ids)
        template_inputs = build_template_inputs(tokenizer, QUESTION, model, MODEL_PATH, device)

        # Clean output: preprocess original (differentiable) then generate
        '''pv_clean = sharegpt_preprocess_differentiable(x_orig01, image_processor, image_aspect_ratio, target_dtype=next(model.parameters()).dtype)

        print("\n=== CLEAN OUTPUT ===")
        clean_text = run_generation_with_images(model, tokenizer, template_inputs, pv_clean, max_new_tokens=MAX_NEW_TOKENS)
        print(clean_text)'''

        if device.type == "cuda":
            torch.cuda.empty_cache()

        # MODIFIED vs Qwen: load the SAME perturbation naming convention used
        # by sharegpt/sharegptAttackBSA.py (includes AttackStartLayer and
        # numLayerstAtAtime in the file name).
        if attck_type=="bsa":
            adv_noise_path = (
                f"{ATTACK_ROOT}/outputsStorage/advOutputsTargeted/{attackSample}/"
                f"adv_ORIG_attackType_{attck_type}_lr_{lr}_eps_{epsilon}_"
                f"AttackStartLayer_{AttackStartLayer}_numLayerstAtAtime_{numLayerstAtAtime}_"
                f"num_steps_{num_steps}_.pt"
            )

        if attck_type=="ega":
            ega_ratio = 0.2
            adv_noise_path = (
                f"{ATTACK_ROOT}/outputsStorage/advOutputsTargeted/{attackSample}/"
                f"adv_ORIG_attackType_{attck_type}"
                f"_lr_{lr}_eps_{epsilon}"
                f"_num_steps_{num_steps}"
                f"_ratio_{ega_ratio}.pt"
            )
        if attck_type=="nllm":
            adv_noise_path = (
                f"{ATTACK_ROOT}/outputsStorage/advOutputsTargeted/{attackSample}/"
                f"adv_ORIG_attackType_{attck_type}"
                f"_lr_{lr}_eps_{epsilon}"
                f"_num_steps_{num_steps}_.pt"
            )

        best_delta = torch.load(adv_noise_path, map_location=device).to(device=device, dtype=x_orig01.dtype)
        #print("best_delta.max()", best_delta.max())
        #print("best_delta.min()", best_delta.min())
        # MODIFIED: build a "weak adversary" - gaussian noise scaled to the same
        # L_inf epsilon bound as the trained ("strong") adversary. The clamping
        # inside adam_attack_original_space (x_orig01 +/- epsilon) applies to
        # whatever delta is passed in, so this receives the exact same L_inf
        # bound treatment as best_delta.
        #weak_delta = torch.randn_like(best_delta) * epsilon
        weak_delta = (best_delta.flatten()[torch.randperm(best_delta.numel(), device=device)] * (torch.randint(0, 2, (best_delta.numel(),), device=device) * 2 - 1)).view_as(best_delta)

        #print("weak_delta.max()", weak_delta.max())
        #print("weak_delta.min()", weak_delta.min())
        x_adv01, best_pert, RightSingularInputAlignmentAgainstAdversary, FlattenedAlignmentDistributionsAdversary = adam_attack_original_space(
            model=model,
            image_processor=image_processor,
            image_aspect_ratio=image_aspect_ratio,
            template_inputs=template_inputs,
            x_orig01=x_orig01,
            attck_type=attck_type,
            num_steps=num_steps,
            lr=lr,
            epsilon=epsilon,
            device=device,
            #save_conv_path=conv_path,
            AttackStartLayer = AttackStartLayer,
            numLayerstAtAtime = numLayerstAtAtime,
            allTopRightSingularVectors = allTopRightSingularVectors,
            best_delta = best_delta
        )
        if attackMode == "vis":
            RightSingularInputAlignmentAgainstAdversary = RightSingularInputAlignmentAgainstAdversary[:6]
            FlattenedAlignmentDistributionsAdversary = FlattenedAlignmentDistributionsAdversary[:6]

        else:
            RightSingularInputAlignmentAgainstAdversary = RightSingularInputAlignmentAgainstAdversary[7:]
            FlattenedAlignmentDistributionsAdversary = FlattenedAlignmentDistributionsAdversary[7:]

        #print("FlattenedAlignmentDistributionsAdversary", FlattenedAlignmentDistributionsAdversary)
        #FlattenedAlignmentDistributionsAdversary = np.array(FlattenedAlignmentDistributionsAdversary.item())


        #for i in range(len(FlattenedAlignmentDistributionsAdversary)):
            #print("FlattenedAlignmentDistributionsAdversary[i].shape", FlattenedAlignmentDistributionsAdversary[i].shape)

        final = RightSingularInputAlignmentAgainstAdversary
        PostAttackAlignments.append(RightSingularInputAlignmentAgainstAdversary)
        #print("final", final)

        #------------------------------------------------------------------------------------------------------------------------------------------------------------------
        x_adv01, best_pert, RightSingularInputAlignmentAgainstOriginal, FlattenedAlignmentDistributionsOriginal = adam_attack_original_space(
            model=model,
            image_processor=image_processor,
            image_aspect_ratio=image_aspect_ratio,
            template_inputs=template_inputs,
            x_orig01=x_orig01,
            attck_type=attck_type,
            num_steps=num_steps,
            lr=lr,
            epsilon=epsilon,
            device=device,
            #save_conv_path=conv_path,
            AttackStartLayer = AttackStartLayer,
            numLayerstAtAtime = numLayerstAtAtime,
            allTopRightSingularVectors = allTopRightSingularVectors,
            best_delta = best_delta*0
        )

        if attackMode == "vis":
            RightSingularInputAlignmentAgainstOriginal = RightSingularInputAlignmentAgainstOriginal[:6]
            FlattenedAlignmentDistributionsOriginal = FlattenedAlignmentDistributionsOriginal[:6]

        else:
            RightSingularInputAlignmentAgainstOriginal = RightSingularInputAlignmentAgainstOriginal[7:]
            FlattenedAlignmentDistributionsOriginal = FlattenedAlignmentDistributionsOriginal[7:]


            #print("len(FlattenedAlignmentDistributionsOriginal)", len(FlattenedAlignmentDistributionsOriginal))

        # MODIFIED: third pass - weak (gaussian, same L_inf bound) adversary.
        x_adv01, best_pert, RightSingularInputAlignmentAgainstWeak, FlattenedAlignmentDistributionsWeak = adam_attack_original_space(
            model=model,
            image_processor=image_processor,
            image_aspect_ratio=image_aspect_ratio,
            template_inputs=template_inputs,
            x_orig01=x_orig01,
            attck_type=attck_type,
            num_steps=num_steps,
            lr=lr,
            epsilon=epsilon,
            device=device,
            AttackStartLayer = AttackStartLayer,
            numLayerstAtAtime = numLayerstAtAtime,
            allTopRightSingularVectors = allTopRightSingularVectors,
            best_delta = weak_delta
        )

        if attackMode == "vis":
            RightSingularInputAlignmentAgainstWeak = RightSingularInputAlignmentAgainstWeak[:6]
            FlattenedAlignmentDistributionsWeak = FlattenedAlignmentDistributionsWeak[:6]
        else:
            RightSingularInputAlignmentAgainstWeak = RightSingularInputAlignmentAgainstWeak[7:]
            FlattenedAlignmentDistributionsWeak = FlattenedAlignmentDistributionsWeak[7:]

        # MODIFIED: compute the L2 difference between the ORIGINAL coeffs and
        # each adversary's coeffs BEFORE doing the token-wise averaging (i.e.
        # at the same stage where the code used to do "coeffs.mean(dim=1)").
        # We square the elementwise difference, apply the exact same
        # ".mean(dim=1)" reduction the helper functions used to apply to
        # "coeffs" itself, then sqrt to get an (RMS-style) L2 distance.
        # This keeps every downstream shape identical to before, so the
        # existing sample-averaging / plotting code below needs no changes.
        DiffStrongThisSample = []
        DiffWeakThisSample = []
        for i in range(len(FlattenedAlignmentDistributionsOriginal)):
            orig_c = FlattenedAlignmentDistributionsOriginal[i]
            adv_c = FlattenedAlignmentDistributionsAdversary[i]
            weak_c = FlattenedAlignmentDistributionsWeak[i]

            # MODIFIED vs Gemma (necessary fix): reduce over the TOKEN axis
            # explicitly instead of a hard-coded dim=1. Unlike Gemma (fixed
            # 896x896 canvas -> the same number of image tokens, hence the
            # same total sequence length N, for every one of the 50 samples),
            # Qwen2.5-VL uses native dynamic-resolution patching, so N (and
            # therefore the language sequence length once the image tokens
            # are spliced in) is different for every image. For the
            # attention-head-style coeffs (shape num_heads, N, D_basis) the
            # token axis is dim=1, which is what Gemma's original dim=1
            # happened to reduce. For the plain-Linear coeffs (shape
            # N, D_basis) the token axis is dim=0, NOT dim=1 -- Gemma's
            # dim=1 reduced over D_basis there instead, which only "worked"
            # because N was constant across samples in that script. Reducing
            # over the true token axis makes every per-sample result a fixed,
            # architecture-defined length (D_basis, or num_heads*D_basis)
            # that no longer depends on how many tokens a given image
            # produced, so the cross-sample torch.stack(...) below is valid
            # regardless of each image's resolution / sequence length.
            token_dim = 0 if orig_c.dim() == 2 else 1

            diffStrong = (orig_c - adv_c).pow(2).mean(dim=token_dim).sqrt().flatten()
            diffWeak = (orig_c - weak_c).pow(2).mean(dim=token_dim).sqrt().flatten()

            DiffStrongThisSample.append(diffStrong)
            DiffWeakThisSample.append(diffWeak)

        AggregationOverFlattenedAlignmentDistributionsOriginal.append(DiffWeakThisSample)
        AggregationFlattenedAlignmentDistributionsAdversary.append(DiffStrongThisSample)

        '''for i in range(len(FlattenedAlignmentDistributionsOriginal)):
            print("FlattenedAlignmentDistributionsOriginal[i].shape", FlattenedAlignmentDistributionsOriginal[i].shape)'''


        averagedAggregationOverFlattenedAlignmentDistributionsOriginal = [
            torch.stack(elements).mean(dim=0)
            for elements in zip(*AggregationOverFlattenedAlignmentDistributionsOriginal)
        ]

        averagedAggregationFlattenedAlignmentDistributionsAdversary = [
            torch.stack(elements).mean(dim=0)
            for elements in zip(*AggregationFlattenedAlignmentDistributionsAdversary)
        ]



        averagedAggregationOverFlattenedAlignmentDistributionsOriginalSTD = [
            torch.stack(elements).std(dim=0)
            for elements in zip(*AggregationOverFlattenedAlignmentDistributionsOriginal)
        ]

        averagedAggregationFlattenedAlignmentDistributionsAdversarySTD = [
            torch.stack(elements).std(dim=0)
            for elements in zip(*AggregationFlattenedAlignmentDistributionsAdversary)
        ]



    # ==================================================================================
    # PAPER-READY PLOTTING
    # Only this section differs from sharegptFullDistancesOverlap.py. Everything above
    # (attack loading, hooks, SVDs, distance computation, aggregation) is unchanged.
    #
    # Changes vs. the original plots:
    #   * single-column figure size (3.4 x 1.7 in) with 7-8 pt serif fonts
    #   * lines instead of thousands of bars; the dense curves and bands are rasterized
    #     inside an otherwise vector PDF, so the files stay small and the text stays sharp
    #   * each figure is saved as both .pdf (for LaTeX) and .png (300 dpi, for preview)
    #   * colour-blind-safe colours, short legend labels, no empty legend box
    #   * light axes (top/right spines removed), y >= 0 for unnormalized curves,
    #     a dashed reference line at 1 for normalized curves
    #   * output goes to sharegpt/<original folder name>PaperReady/ so the original figures
    #     are not overwritten
    # ==================================================================================
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 0.6,
        "pdf.fonttype": 42,          # embed TrueType fonts (required by most venues)
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })

    FIG_W, FIG_H = 3.4, 1.7                       # inches; fits one column of ICCV/NeurIPS
    C_ADV, C_NOISE = "#D55E00", "#0072B2"         # Okabe-Ito vermillion / blue
    LBL_ADV, LBL_NOISE = "Adversarial", "Gaussian noise"
    PAPER_ROOT = "sharegpt"

    def _panel_title(lbl):
        name = lbl.replace("(vis)", "").strip()
        if attackMode == "vis":
            return f"{name} (vision block {VisionLayerTrack})"
        return f"{name} (LLM layer {LanLayerTrack})"

    def _finish_axes(ax, n_points, ylabel, title, headroom=1.18):
        ax.set_xlim(0, n_points - 1)
        ax.set_xlabel(r"Right singular vector index (top $\rightarrow$ bottom)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(direction="out")
        ax.margins(x=0)
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, y0 + (y1 - y0) * headroom)   # room for the legend
        ax.legend(frameon=False, loc="upper center", ncol=2,
                  handlelength=1.4, columnspacing=1.2, borderaxespad=0.1)

    def _save_fig(fig, subdir, stem):
        out_dir = os.path.join(PAPER_ROOT, f"{subdir}PaperReadyTargeted_{attck_type}")
        os.makedirs(out_dir, exist_ok=True)
        for ext in ("pdf", "png"):
            path = os.path.join(out_dir, f"{stem}.{ext}")
            fig.savefig(path)
            print(f"Saved: {path}")
        plt.close(fig)

    for i in range(len(averagedAggregationOverFlattenedAlignmentDistributionsOriginal)):
        print("FlattenedAlignmentDistributionsAdversary[i].shape", averagedAggregationFlattenedAlignmentDistributionsAdversary[i].shape)
        print("FlattenedAlignmentDistributionsOriginal[i].shape", averagedAggregationOverFlattenedAlignmentDistributionsOriginal[i].shape)

        weak = averagedAggregationOverFlattenedAlignmentDistributionsOriginal[i].detach().to(torch.float32).cpu().numpy()
        strong = averagedAggregationFlattenedAlignmentDistributionsAdversary[i].detach().to(torch.float32).cpu().numpy()

        weak_mean = np.mean(weak)
        strong_mean = np.mean(strong)

        weak_norm = weak / weak_mean
        strong_norm = strong / strong_mean

        L = len(weak)
        x = np.arange(L)

        label = point_labels[i].replace("\n", " ").strip()
        title = _panel_title(label)
        stem = (f"{label.replace(' ', '_')}_attackSample_{attackSample}_attackMode_{attackMode}"
                f"_LanLayerTrack_{LanLayerTrack}_VisionLayerTrack_{VisionLayerTrack}")

        # ---------------- (1) mean curves, unnormalized ----------------
        fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
        ax.plot(x, weak, color=C_NOISE, lw=0.5, label=LBL_NOISE, rasterized=True, zorder=2)
        ax.plot(x, strong, color=C_ADV, lw=0.5, label=LBL_ADV, rasterized=True, zorder=3)
        ax.set_ylim(bottom=0)
        _finish_axes(ax, L, r"RMS $\Delta\gamma_j$", title)
        _save_fig(fig, "OverlapDistancesAvg", stem)

        # CSV logging: unchanged from the original script (same path and columns)
        save_dir = f"sharegpt/OverlapDistancesAvg"
        os.makedirs(save_dir, exist_ok=True)
        weak_vs_strong_l2 = float(np.linalg.norm(strong - weak))
        csv_path = os.path.join(save_dir, "weak_vs_strong_l2_summary.csv")
        write_header = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as csv_f:
            csv_writer = csv.writer(csv_f)
            if write_header:
                csv_writer.writerow([
                    "LanLayerTrack", "VisionLayerTrack", "attackMode",
                    "point_label", "weak_vs_strong_l2_distance"
                ])
            csv_writer.writerow([
                LanLayerTrack, VisionLayerTrack, attackMode,
                label, weak_vs_strong_l2
            ])
        print(f"Logged weak-vs-strong L2 distance ({weak_vs_strong_l2:.6f}) to: {csv_path}")

        weak_std = averagedAggregationOverFlattenedAlignmentDistributionsOriginalSTD[i].detach().to(torch.float32).cpu().numpy()
        strong_std = averagedAggregationFlattenedAlignmentDistributionsAdversarySTD[i].detach().to(torch.float32).cpu().numpy()

        weak_std_norm = weak_std / weak_mean
        strong_std_norm = strong_std / strong_mean

        # ---------------- (2) mean +/- std, unnormalized ----------------
        fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
        ax.fill_between(x, np.clip(weak - weak_std, 0, None), weak + weak_std,
                        color=C_NOISE, alpha=0.25, lw=0, rasterized=True, zorder=1)
        ax.fill_between(x, np.clip(strong - strong_std, 0, None), strong + strong_std,
                        color=C_ADV, alpha=0.25, lw=0, rasterized=True, zorder=2)
        ax.plot(x, weak, color=C_NOISE, lw=0.5, label=LBL_NOISE, rasterized=True, zorder=3)
        ax.plot(x, strong, color=C_ADV, lw=0.5, label=LBL_ADV, rasterized=True, zorder=4)
        ax.set_ylim(bottom=0)
        _finish_axes(ax, L, r"RMS $\Delta\gamma_j$ (mean $\pm$ std)", title)
        _save_fig(fig, "OverlapDistancesAvgStdBands", stem)

        # ---------------- (3) mean +/- std, each curve divided by its own mean ----------------
        fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
        ax.fill_between(x, weak_norm - weak_std_norm, weak_norm + weak_std_norm,
                        color=C_NOISE, alpha=0.2, lw=0, rasterized=True, zorder=1)
        ax.fill_between(x, strong_norm - strong_std_norm, strong_norm + strong_std_norm,
                        color=C_ADV, alpha=0.2, lw=0, rasterized=True, zorder=2)
        ax.plot(x, weak_norm, color=C_NOISE, lw=0.5, label=LBL_NOISE, rasterized=True, zorder=3)
        ax.plot(x, strong_norm, color=C_ADV, lw=0.5, label=LBL_ADV, rasterized=True, zorder=4)
        ax.axhline(1.0, color="0.4", lw=0.5, ls="--", zorder=5)
        _finish_axes(ax, L, r"Normalized RMS $\Delta\gamma_j$", title)
        _save_fig(fig, "OverlapDistancesAvgStdBandsNormalized", stem)


if __name__ == "__main__":
    main()
