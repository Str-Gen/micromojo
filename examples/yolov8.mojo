"""Single-image YOLOv8n inference with tinygrad's COCO checkpoint.

    pixi run yolov8 -- image.jpg weights.safetensors output.jpg [cpu|gpu]
"""

from std.python import Python, PythonObject
from std.sys import argv
from micromojo import Conv2d, Device, Tensor, log_softmax, max_pool2d
from micromojo.nn import sigmoid, silu

comptime F32 = Tensor[DType.float32]
comptime I32 = Tensor[DType.int32]


def tensor(array: PythonObject, device: Device) raises -> F32:
    var shape = [Int(py=d) for d in array.shape]
    var values = [Float32(py=v) for v in array.ravel().tolist()]
    return F32(values, shape^, device)


def upsample(x: F32) raises -> F32:
    var s = x.shape()
    var c = s[1]
    var h = s[2]
    var w = s[3]
    return (
        x.reshape([1, c, h, 1, w, 1])
        .expand([1, c, h, 2, w, 2])
        .reshape([1, c, 2 * h, 2 * w])
    )


def pool(x: F32) raises -> F32:
    # Repeating the border gives the same maximum as padding with -inf,
    # even when every activation in a window is negative.
    var padded = x.copy()
    for axis in range(2, 4):
        var n = x.shape()[axis]
        var ids = [Int32(min(max(i, 0), n - 1)) for i in range(-2, n + 2)]
        padded = padded.gather(I32(ids, [n + 4], x.device()), axis)
    return max_pool2d(padded, 5, 1)


@fieldwise_init
struct YOLOv8n:
    var weights: Dict[String, F32]

    def block(self, x: F32, name: String, stride: Int = 1) raises -> F32:
        # Fold frozen BatchNorm into the convolution for inference.
        ref w = self.weights[name + ".conv.weight"]
        var bn = name + ".bn."
        var scale = (
            self.weights[bn + "weight"]
            / (self.weights[bn + "running_var"] + 0.001).sqrt()
        )
        var bias = (
            self.weights[bn + "bias"]
            - self.weights[bn + "running_mean"] * scale
        )
        var conv = Conv2d(
            w * scale.reshape([-1, 1, 1, 1]),
            bias^,
            stride,
            w.shape()[2] // 2,
            1,
        )
        return silu(conv(x))

    def c2f(
        self, x: F32, name: String, repeats: Int = 1, shortcut: Bool = False
    ) raises -> F32:
        var y = self.block(x, name + ".cv1")
        var parts = y.split(y.shape()[1] // 2, 1)
        for i in range(repeats):
            var key = name + String(t".bottleneck.{i}")
            var z = self.block(
                self.block(parts[i + 1], key + ".cv1"), key + ".cv2"
            )
            if shortcut:
                z = z + parts[i + 1]
            parts.append(z^)
        return self.block(F32.cat(parts, 1), name + ".cv2")

    def features(self, image: F32) raises -> List[F32]:
        var x = self.block(self.block(image, "net.b1.0", 2), "net.b1.1", 2)
        x = self.c2f(x, "net.b2.0", 1, True)
        var p3 = self.c2f(self.block(x, "net.b2.1", 2), "net.b2.2", 2, True)
        var p4 = self.c2f(self.block(p3, "net.b3.0", 2), "net.b3.1", 2, True)
        var p5 = self.c2f(self.block(p4, "net.b4.0", 2), "net.b4.1", 1, True)

        # Spatial pyramid pooling, followed by top-down and bottom-up fusion.
        var y = self.block(p5, "net.b5.0.cv1")
        var a = pool(y)
        var b = pool(a)
        var c = pool(b)
        p5 = self.block(F32.cat([y^, a^, b^, c^], 1), "net.b5.0.cv2")
        var mid = self.c2f(F32.cat([upsample(p5), p4^], 1), "fpn.n1")
        var fine = self.c2f(F32.cat([upsample(mid), p3^], 1), "fpn.n2")
        mid = self.c2f(
            F32.cat([self.block(fine, "fpn.n3", 2), mid^], 1), "fpn.n4"
        )
        var coarse = self.c2f(
            F32.cat([self.block(mid, "fpn.n5", 2), p5^], 1), "fpn.n6"
        )
        return [fine^, mid^, coarse^]

    def head(self, x: F32, name: String) raises -> F32:
        var y = self.block(self.block(x, name + ".0"), name + ".1")
        var conv = Conv2d(
            self.weights[name + ".2.weight"].copy(),
            self.weights[name + ".2.bias"].copy(),
            1,
            0,
            1,
        )
        return conv(y)

    def detect(self, image: F32) raises -> List[Box]:
        return self.detect_maps(self.features(image))

    def detect_maps(self, maps: List[F32]) raises -> List[Box]:
        # Queue all three scales before the first host read. Decode the
        # combined cells once, preserving fine-to-coarse order.
        var sides = List[F32]()
        var classes = List[F32]()
        for i in range(3):
            sides.append(
                self.head(maps[i], String(t"head.cv2.{i}")).reshape([4, 16, -1])
            )
            classes.append(
                self.head(maps[i], String(t"head.cv3.{i}")).reshape([80, -1])
            )

        # DFL decodes each side as the expected bin number.
        var logits = F32.cat(sides, 2)
        var bins = self.weights["head.dfl.conv.weight"].reshape([1, 16, 1])
        var distances = (log_softmax(logits, 1).exp() * bins).sum(1)
        var best = sigmoid(F32.cat(classes, 1).transpose()).top_two()
        var dist = distances.values()
        var ids = best[0].values()
        var probs = best[1].values()
        var total = distances.shape()[1]
        var boxes = List[Box]()
        var offset = 0
        for i in range(3):
            ref x = maps[i]
            var cells = x.shape()[2] * x.shape()[3]
            var stride = Float32(8 << i)
            var width = x.shape()[3]
            for j in range(cells):
                var cell = offset + j
                if probs[2 * cell] < 0.25:
                    continue
                var cx = Float32(j % width) + 0.5
                var cy = Float32(j // width) + 0.5
                boxes.append(
                    Box(
                        (cx - dist[cell]) * stride,
                        (cy - dist[total + cell]) * stride,
                        (cx + dist[2 * total + cell]) * stride,
                        (cy + dist[3 * total + cell]) * stride,
                        probs[2 * cell],
                        Int(ids[2 * cell]),
                    )
                )
            offset += cells
        return suppress(boxes^)


@fieldwise_init
struct Box(Copyable):
    var left: Float32
    var top: Float32
    var right: Float32
    var bottom: Float32
    var score: Float32
    var label: Int

    def area(self) -> Float32:
        return (self.right - self.left) * (self.bottom - self.top)

    def overlaps(self, other: Self) -> Bool:
        var w = min(self.right, other.right) - max(self.left, other.left)
        var h = min(self.bottom, other.bottom) - max(self.top, other.top)
        return (
            w > 0
            and h > 0
            and w * h > 0.45 * (self.area() + other.area() - w * h)
        )


def suppress(var boxes: List[Box]) -> List[Box]:
    # Match tinygrad's triangular IoU mask. Even a suppressed higher-scoring
    # box can suppress a later box of the same class.
    var kept = List[Box]()
    for i in range(min(300, len(boxes))):
        var best = i
        for j in range(i + 1, len(boxes)):
            if boxes[j].score > boxes[best].score:
                best = j
        if best != i:
            var tmp = boxes[i].copy()
            boxes[i] = boxes[best].copy()
            boxes[best] = tmp^
        var keep = True
        for j in range(i):
            if boxes[j].label == boxes[i].label and boxes[j].overlaps(boxes[i]):
                keep = False
                break
        if keep:
            kept.append(boxes[i].copy())
    return kept^


# fmt: off
comptime COCO = (
    "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,"
    "traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,"
    "horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,"
    "tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,"
    "baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,"
    "cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,"
    "carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,"
    "dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,"
    "microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,"
    "teddy bear,hair drier,toothbrush"
)
# fmt: on


def load_model(path: String, device: Device) raises -> YOLOv8n:
    var safe = Python.import_module("safetensors.numpy")
    var state = safe.load_file(path)
    if Int(py=state["net.b1.0.conv.weight"].shape[0]) != 16:
        raise Error("expected tinygrad's YOLOv8n checkpoint")
    var weights = Dict[String, F32]()
    for key in state:
        var name = String(py=key)
        if not name.endswith("num_batches_tracked"):
            weights[name] = tensor(state[key], device)
    return YOLOv8n(weights^)


def main() raises:
    var args = argv()
    if (
        len(args) < 4
        or len(args) > 5
        or (len(args) == 5 and args[4] != "cpu" and args[4] != "gpu")
    ):
        raise Error("usage: yolov8 image weights.safetensors output [cpu|gpu]")
    var device = (
        Device.gpu() if len(args) == 5 and args[4] == "gpu" else Device()
    )
    var cv = Python.import_module("cv2")
    var image = cv.imread(args[1])
    if not Bool(py=Python.import_module("builtins").hasattr(image, "shape")):
        raise Error("cannot read image")
    var h = Int(py=image.shape[0])
    var w = Int(py=image.shape[1])
    var gain = 640.0 / Float64(max(h, w))
    var nh = max(1, Int(round(Float64(h) * gain)))
    var nw = max(1, Int(round(Float64(w) * gain)))
    var dh = (640 - nh) % 32
    var dw = (640 - nw) % 32
    var resized = cv.resize(image, Python.tuple(nw, nh))
    var padded = cv.copyMakeBorder(
        resized,
        dh // 2,
        dh - dh // 2,
        dw // 2,
        dw - dw // 2,
        cv.BORDER_CONSTANT,
        value=Python.tuple(114, 114, 114),
    )
    var rgb = cv.cvtColor(padded, cv.COLOR_BGR2RGB).astype("float32")
    var x = (
        tensor(rgb, device).permute([2, 0, 1]).reshape([1, 3, nh + dh, nw + dw])
        / 255.0
    )

    var model = load_model(args[2], device)
    var boxes = model.detect(x)
    var names = COCO.split(",")
    var dx = (Float64(nw + dw) - Float64(w) * gain) / 2
    var dy = (Float64(nh + dh) - Float64(h) * gain) / 2
    for box in boxes:
        var left = min(w, max(0, Int((Float64(box.left) - dx) / gain)))
        var right = min(w, max(0, Int((Float64(box.right) - dx) / gain)))
        var top = min(h, max(0, Int((Float64(box.top) - dy) / gain)))
        var bottom = min(h, max(0, Int((Float64(box.bottom) - dy) / gain)))
        var label = String(names[box.label])
        print(label, box.score, left, top, right, bottom)
        var color = Python.tuple(0, 220, 255)
        cv.rectangle(
            image,
            Python.tuple(left, top),
            Python.tuple(right, bottom),
            color,
            2,
        )
        var percent = Int(round(box.score * 100))
        cv.putText(
            image,
            label + String(t" {percent}%"),
            Python.tuple(left, max(16, top - 5)),
            cv.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )
    if not Bool(py=cv.imwrite(args[3], image)):
        raise Error("cannot write output image")
    print(len(boxes), "detections saved to", args[3])
