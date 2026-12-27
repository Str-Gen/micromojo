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
    if (len(args) >= 2 and args[1] != "cpu" and args[1] != "gpu") or (
        len(args) >= 3 and args[2] != "jepa"
    ):
        raise Error("usage: architecture-ramp [cpu|gpu] [jepa [probe ...]]")
    if len(args) >= 3:
        var probes = List[Int]()
        for i in range(3, len(args)):
            var number = Int(args[i])
            if not 46 <= number <= 59 or number in probes:
                raise Error("expected distinct JEPA probe numbers from 46 to 59")
            probes.append(number)
        var device = Device(gpu=args[1] == "gpu", cache_bytes=16 << 20)
        print("JEPA ramp on", device.name(), "(FP32)")
        run_jepa(device, probes)
        return device.synchronize()
    run(len(args) == 1 or args[1] == "gpu")


def run(gpu: Bool) raises:
    comptime mse = mse_loss[.float32]
    var device = Device(gpu=gpu, cache_bytes=16 << 20)
    print("Architecture ramp on", device.name(), "(FP32)")
    var rng = RNG(42)
    var x = rng.uniform([BATCH, WIDTH], -1, 1, device, requires_grad=False)
    var y = F32([0.3, -0.7], [BATCH, 1], device)
    var labels = I32([0, 2], [BATCH], device)
    var penalties: List[String] = ["OLS", "ridge", "lasso", "elastic net"]
    for i in range(len(penalties)):
        var model = Regression(device, rng)
        var l1: Float64 = 0.01 if i >= 2 else 0.0
        var l2: Float64 = 0.01 if i == 1 or i == 3 else 0.0
        run_probe("regression / " + penalties[i], model, x, Objective(y, mse, l1=l1, l2=l2))
    run_probe("regression / additive quadratic", Regression(device, rng, polynomial=True), x, Objective(y, mse))
    var binary = F32([0, 1], [BATCH, 1], device)
    run_probe("regression / binary logistic", Regression(device, rng), x, Objective(binary, bce_with_logits[.float32]))
    probe("regression / multinomial logistic", Regression(device, rng, 3), x, labels, 3)
    var counts = F32([1, 3], [BATCH, 1], device)
    run_probe("regression / Poisson log link", Regression(device, rng), x, Objective(counts, poisson_nll[.float32]))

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
        var activation_rng = RNG(101)
        probe("DNN activation / " + activations[kind], DNN(device, activation_rng, kind), x, labels, 3)

    run_probe("autoencoder / bottleneck 8-3-8", Autoencoder(device, rng), x, Objective(x, mse))
    run_probe("autoencoder / tied decoder weights", Autoencoder(device, rng, True), x, Objective(x, mse))
    var corrupted = x + rng.uniform(x.shape(), -0.2, 0.2, device, requires_grad=False)
    run_probe("autoencoder / denoising", Autoencoder(device, rng), corrupted, Objective(x, mse))

    var ids = I32([0, 1, 1, 3, 4, 4, 3, 2, 1, 0], [BATCH, TOKENS], device)
    probe("embedding / repeated ids + mean pooling", TokenClassifier(device, rng), ids, labels, 3)
    var pairs = x.reshape([BATCH, 1, WIDTH]).expand([BATCH, 2, WIDTH])
    pairs = pairs + rng.uniform(pairs.shape(), -0.1, 0.1, device, requires_grad=False)
    var positives = I32([0, 1], [BATCH], device)
    probe("embedding / Siamese cosine InfoNCE", Siamese(device, rng), pairs, positives, BATCH)

    var image = rng.uniform([BATCH, 1, 7, 7], -1, 1, device, requires_grad=False)
    probe("CNN / padded convolution + max pool", CNN(device, rng), image, labels, 3)
    var rgb = rng.uniform([BATCH, 3, 7, 7], -1, 1, device, requires_grad=False)
    probe("CNN / residual block + training BatchNorm", Residual(device, rng), rgb, labels, 3)
    var diffusion = diffusion_batch(x, rng)
    run_probe(
        "diffusion / time-conditioned MLP epsilon prediction",
        DiffusionMLP(device, rng, diffusion[2]),
        diffusion[0],
        Objective(diffusion[1], mse),
    )
    var image_diffusion = diffusion_batch(image, rng)
    run_probe(
        "diffusion / time-conditioned residual CNN epsilon prediction",
        DiffusionCNN(device, rng, image_diffusion[2]),
        image_diffusion[0],
        Objective(image_diffusion[1], mse),
    )

    var sequence = rng.uniform([BATCH, TOKENS, WIDTH], -0.5, 0.5, device, requires_grad=False)
    probe("sequence / unrolled LSTM", LSTM(device, rng), sequence, labels, 3)
    var sequence_labels = I32([0, 1, 2, 0, 1, 2, 1, 0, 2, 1], [BATCH * TOKENS], device)
    probe("attention / scaled dot product", Attention(device, rng, 0), sequence, sequence_labels, 3)
    check_rope(device)
    probe("attention / RoPE scaled dot product", Attention(device, rng, 1), sequence, sequence_labels, 3)
    check_attention(device, 2)
    probe("attention / noncausal linear ELU+1", Attention(device, rng, 2), sequence, sequence_labels, 3)
    check_attention(device, 3)
    var causal = Attention(device, rng, 3)
    check_sequence_causality(causal, sequence)
    probe("attention / causal recurrent linear ELU+1", causal, sequence, sequence_labels, 3)

    var scan = SelectiveSSM(device, rng)
    check_scan(scan, device)
    check_sequence_causality(scan, sequence)
    var sequence_target = sequence * 0.4
    run_probe("SSM / input-selective recurrence", scan, sequence, Objective(sequence_target, mse))
    var mamba = Mamba(device, rng)
    check_sequence_causality(mamba, sequence)
    run_probe(
        "Mamba-1 / causal depthwise conv + selective scan + SiLU gate", mamba, sequence, Objective(sequence_target, mse)
    )

    # Preserve the previously exercised full decoder compositions.
    var language_ids = I32([0, 1, 2, 3, 4, 4, 3, 2, 1, 0], [BATCH, TOKENS], device)
    var next_ids = I32([1, 2, 3, 4, 5, 3, 2, 1, 0, 6], [BATCH * TOKENS], device)
    var transformer = Transformer(device, rng, False)
    check_causality(transformer, language_ids)
    probe("decoder / causal Transformer + LayerNorm + MHA", transformer, language_ids, next_ids, VOCAB)
    var modern = Transformer(device, rng, True)
    check_causality(modern, language_ids)
    probe("decoder / RMSNorm + shared KV + RoPE + SwiGLU", modern, language_ids, next_ids, VOCAB)
    var moe = Transformer(device, rng, True, True)
    check_routing(moe, device)
    check_causality(moe, language_ids)
    probe("decoder / top-2 MoE (packed execution)", moe, language_ids, next_ids, VOCAB)

    check_attention(device, 4)
    probe(
        "attention / eager online-softmax reference",
        Attention(device, rng, 4),
        sequence,
        sequence_labels,
        3,
    )
    for kind in range(5, 7):
        check_attention(device, kind)
        var model = Attention(device, rng, kind)
        check_sequence_causality(model, sequence)
        var name = "attention / tiled causal" if kind == 5 else "attention / causal sliding window"
        probe(name, model, sequence, sequence_labels, 3)
    var latent = LatentAttention(device, rng)
    check_latent(latent, device)
    check_sequence_causality(latent, sequence)
    probe("attention / shared latent KV + decoupled RoPE", latent, sequence, sequence_labels, 3)
    var compressed = CompressedAttention(device, rng)
    check_compressed(compressed, device)
    check_sequence_causality(compressed, sequence)
    probe("attention / sliding window + learned block summaries", compressed, sequence, sequence_labels, 3)
    run_jepa(device)
    device.synchronize()
