"""Exercise two complete training steps per architecture on the requested device."""

from std.sys import argv
from micromojo import Device, RNG
from micromojo.nn import bce_with_logits, mse_loss, poisson_nll
from ramp_common import BATCH, TOKENS, WIDTH, VOCAB, F32, I32, Objective, probe, run_probe
from ramp_compressed import CompressedAttention, check_compressed
from ramp_latent import LatentAttention, check_latent
from ramp_jepa import run_jepa
from ramp_models import CNN, Residual, LSTM, Transformer, check_causality, check_routing
from ramp_learning import Regression, DNN, Autoencoder, TokenClassifier, Siamese, DiffusionMLP, DiffusionCNN, diffusion_batch
from ramp_sequence import (
    Attention,
    SelectiveSSM,
    Mamba,
    check_attention,
    check_scan,
    check_rope,
    check_sequence_causality,
)


def main() raises:
    var args = argv()
    if len(args) >= 2 and args[1] != "cpu" and args[1] != "gpu":
        raise Error("usage: architecture-ramp [cpu|gpu] [jepa] [probe ...]")
    var jepa = len(args) >= 3 and args[2] == "jepa"
    var probes = List[Int]()
    for i in range(3 if jepa else 2, len(args)):
        var number = Int(args[i])
        if not (46 if jepa else 1) <= number <= 60 or number in probes:
            if jepa:
                raise Error("expected distinct JEPA probe numbers from 46 to 60")
            raise Error("expected distinct probe numbers from 1 to 60")
        probes.append(number)
    if jepa and not probes:
        probes = List(range(46, 61))
    run(len(args) == 1 or args[1] == "gpu", probes)


def run(gpu: Bool, probes: List[Int] = []) raises:
    var last_core = 45 if not probes else 0
    var visual = not probes
    for number in probes:
        if number <= 45:
            last_core = max(last_core, number)
        else:
            visual = True
    var device = Device(gpu=gpu, cache_bytes=16 << 20)
    print("Architecture ramp on" if last_core else "JEPA ramp on", device.name(), "(FP32)")
    if last_core:
        _run_core(device, probes, last_core)
    if visual:
        run_jepa(device, probes)
    device.synchronize()


def _run_core(device: Device, probes: List[Int], last: Int) raises:
    # Construct models and inputs in full-ramp order to preserve each
    # probe's RNG offset. Only selected models run checks and updates.
    def take(number: Int) {imm} -> Bool:
        return not probes or number in probes

    comptime mse = mse_loss[.float32]
    var rng = RNG(42)
    var x = rng.uniform([BATCH, WIDTH], -1, 1, device, requires_grad=False)
    var y = F32([0.3, -0.7], [BATCH, 1], device)
    var labels = I32([0, 2], [BATCH], device)
    var penalties: List[String] = ["OLS", "ridge", "lasso", "elastic net"]
    for i in range(len(penalties)):
        var model = Regression(device, rng)
        var l1: Float64 = 0.01 if i >= 2 else 0.0
        var l2: Float64 = 0.01 if i == 1 or i == 3 else 0.0
        if take(1 + i):
            run_probe("regression / " + penalties[i], model, x, Objective(y, mse, l1=l1, l2=l2))
    var quadratic = Regression(device, rng, polynomial=True)
    if take(5):
        run_probe("regression / additive quadratic", quadratic, x, Objective(y, mse))
    var binary = F32([0, 1], [BATCH, 1], device)
    var logistic = Regression(device, rng)
    if take(6):
        run_probe("regression / binary logistic", logistic, x, Objective(binary, bce_with_logits[.float32]))
    var multi = Regression(device, rng, 3)
    if take(7):
        probe("regression / multinomial logistic", multi, x, labels, 3)
    var counts = F32([1, 3], [BATCH, 1], device)
    var poisson = Regression(device, rng)
    if take(8):
        run_probe("regression / Poisson log link", poisson, x, Objective(counts, poisson_nll[.float32]))
    if last <= 8:
        return

    var activations: List[String] = [
        "identity",
        "ReLU",
        "leaky ReLU",
        "PReLU",
        "sigmoid",
        "tanh",
        "ELU",
        "SELU",
        "softplus",
        "SiLU",
        "GELU (tanh approximation)",
        "Mish",
        "softsign",
    ]
    for kind in range(len(activations)):
        # Same weights/input in every activation probe isolate the changed nonlinearity.
        if take(9 + kind):
            var activation_rng = RNG(101)
            probe("DNN activation / " + activations[kind], DNN(device, activation_rng, kind), x, labels, 3)
    if last <= 21:
        return

    var bottleneck = Autoencoder(device, rng)
    if take(22):
        run_probe("autoencoder / bottleneck 8-3-8", bottleneck, x, Objective(x, mse))
    var tied = Autoencoder(device, rng, True)
    if take(23):
        run_probe("autoencoder / tied decoder weights", tied, x, Objective(x, mse))
    var corrupted = x + rng.uniform(x.shape(), -0.2, 0.2, device, requires_grad=False)
    var denoiser = Autoencoder(device, rng)
    if take(24):
        run_probe("autoencoder / denoising", denoiser, corrupted, Objective(x, mse))

    var ids = I32([0, 1, 1, 3, 4, 4, 3, 2, 1, 0], [BATCH, TOKENS], device)
    var classifier = TokenClassifier(device, rng)
    if take(25):
        probe("embedding / repeated ids + mean pooling", classifier, ids, labels, 3)
    var pairs = x.reshape([BATCH, 1, WIDTH]).expand([BATCH, 2, WIDTH])
    pairs = pairs + rng.uniform(pairs.shape(), -0.1, 0.1, device, requires_grad=False)
    var positives = I32([0, 1], [BATCH], device)
    var siamese = Siamese(device, rng)
    if take(26):
        probe("embedding / Siamese cosine InfoNCE", siamese, pairs, positives, BATCH)
    if last <= 26:
        return

    var image = rng.uniform([BATCH, 1, 7, 7], -1, 1, device, requires_grad=False)
    var cnn = CNN(device, rng)
    if take(27):
        probe("CNN / padded convolution + max pool", cnn, image, labels, 3)
    var rgb = rng.uniform([BATCH, 3, 7, 7], -1, 1, device, requires_grad=False)
    var residual = Residual(device, rng)
    if take(28):
        probe("CNN / residual block + training BatchNorm", residual, rgb, labels, 3)
    var diffusion = diffusion_batch(x, rng)
    var mlp = DiffusionMLP(device, rng, diffusion[2])
    if take(29):
        run_probe(
            "diffusion / time-conditioned MLP epsilon prediction", mlp, diffusion[0], Objective(diffusion[1], mse)
        )
    var image_diffusion = diffusion_batch(image, rng)
    var noise = DiffusionCNN(device, rng, image_diffusion[2])
    if take(30):
        run_probe(
            "diffusion / time-conditioned residual CNN epsilon prediction", noise,
            image_diffusion[0], Objective(image_diffusion[1], mse),
        )
    if last <= 30:
        return

    var sequence = rng.uniform([BATCH, TOKENS, WIDTH], -0.5, 0.5, device, requires_grad=False)
    var lstm = LSTM(device, rng)
    if take(31):
        probe("sequence / unrolled LSTM", lstm, sequence, labels, 3)
    var sequence_labels = I32([0, 1, 2, 0, 1, 2, 1, 0, 2, 1], [BATCH * TOKENS], device)
    var standard = Attention(device, rng, 0)
    if take(32):
        probe("attention / scaled dot product", standard, sequence, sequence_labels, 3)
    var rotary = Attention(device, rng, 1)
    if take(33):
        check_rope(device)
        probe("attention / RoPE scaled dot product", rotary, sequence, sequence_labels, 3)
    var linear = Attention(device, rng, 2)
    if take(34):
        check_attention(device, 2)
        probe("attention / noncausal linear ELU+1", linear, sequence, sequence_labels, 3)
    var causal = Attention(device, rng, 3)
    if take(35):
        check_attention(device, 3)
        check_sequence_causality(causal, sequence)
        probe("attention / causal recurrent linear ELU+1", causal, sequence, sequence_labels, 3)

    var scan = SelectiveSSM(device, rng)
    var sequence_target = sequence * 0.4
    if take(36):
        check_scan(scan, device)
        check_sequence_causality(scan, sequence)
        run_probe("SSM / input-selective recurrence", scan, sequence, Objective(sequence_target, mse))
    var mamba = Mamba(device, rng)
    if take(37):
        check_sequence_causality(mamba, sequence)
        run_probe(
            "Mamba-1 / causal depthwise conv + selective scan + SiLU gate", mamba, sequence, Objective(sequence_target, mse)
        )
    if last <= 37:
        return

    # Preserve the previously exercised full decoder compositions.
    var language_ids = I32([0, 1, 2, 3, 4, 4, 3, 2, 1, 0], [BATCH, TOKENS], device)
    var next_ids = I32([1, 2, 3, 4, 5, 3, 2, 1, 0, 6], [BATCH * TOKENS], device)
    var transformer = Transformer(device, rng, False)
    if take(38):
        check_causality(transformer, language_ids)
        probe("decoder / causal Transformer + LayerNorm + MHA", transformer, language_ids, next_ids, VOCAB)
    var modern = Transformer(device, rng, True)
    if take(39):
        check_causality(modern, language_ids)
        probe("decoder / RMSNorm + shared KV + RoPE + SwiGLU", modern, language_ids, next_ids, VOCAB)
    var moe = Transformer(device, rng, True, True)
    if take(40):
        check_routing(moe, device)
        check_causality(moe, language_ids)
        probe("decoder / top-2 MoE (packed execution)", moe, language_ids, next_ids, VOCAB)
    if last <= 40:
        return

    var eager = Attention(device, rng, 4)
    if take(41):
        check_attention(device, 4)
        probe("attention / eager online-softmax reference", eager, sequence, sequence_labels, 3)
    for number in range(42, 44):
        var kind = 5 + number - 42
        var model = Attention(device, rng, kind)
        if take(number):
            check_attention(device, kind)
            check_sequence_causality(model, sequence)
            var name = "attention / tiled causal" if kind == 5 else "attention / causal sliding window"
            probe(name, model, sequence, sequence_labels, 3)
    if last <= 43:
        return
    var latent = LatentAttention(device, rng)
    if take(44):
        check_latent(latent, device)
        check_sequence_causality(latent, sequence)
        probe("attention / shared latent KV + decoupled RoPE", latent, sequence, sequence_labels, 3)
    var compressed = CompressedAttention(device, rng)
    if take(45):
        check_compressed(compressed, device)
        check_sequence_causality(compressed, sequence)
        probe("attention / sliding window + learned block summaries", compressed, sequence, sequence_labels, 3)
