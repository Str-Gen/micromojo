"""FP64 host arithmetic for FP32 QR and singular value decomposition."""

from std.math import isfinite, sqrt


def _identity(n: Int) -> List[Float64]:
    var result = List[Float64](length=n * n, fill=0)
    for i in range(n):
        result[i * n + i] = 1
    return result^


def _finite(value: Float32) raises -> Float64:
    if not isfinite(value):
        raise Error("matrix decomposition requires finite values")
    return Float64(value)


def _qr(
    input: List[Float32], offset: Int, rows: Int, cols: Int
) raises -> Tuple[List[Float64], List[Float64]]:
    var r = List[Float64](capacity=rows * cols)
    for i in range(rows * cols):
        r.append(_finite(input[offset + i]))
    var q = _identity(rows)
    var reflector = List[Float64](length=rows, fill=0)
    for col in range(min(rows, cols)):
        var norm: Float64 = 0
        for i in range(col, rows):
            var value = r[i * cols + col]
            reflector[i] = value
            norm += value * value
        if norm == 0:
            continue
        norm = sqrt(norm)
        var diagonal = -norm if reflector[col] >= 0 else norm
        reflector[col] -= diagonal
        var squared: Float64 = 0
        for i in range(col, rows):
            squared += reflector[i] * reflector[i]
        var beta = 2 / squared
        for j in range(col + 1, cols):
            var dot: Float64 = 0
            for i in range(col, rows):
                dot += reflector[i] * r[i * cols + j]
            for i in range(col, rows):
                r[i * cols + j] -= (beta * dot) * reflector[i]
        r[col * cols + col] = diagonal
        for i in range(col + 1, rows):
            r[i * cols + col] = 0
        for i in range(rows):
            var dot: Float64 = 0
            for j in range(col, rows):
                dot += q[i * rows + j] * reflector[j]
            for j in range(col, rows):
                q[i * rows + j] -= (beta * dot) * reflector[j]
    return (q^, r^)


def _rotate(
    mut matrix: List[Float64],
    rows: Int,
    cols: Int,
    p: Int,
    q: Int,
    cosine: Float64,
    sine: Float64,
):
    for i in range(rows):
        var x = matrix[i * cols + p]
        var y = matrix[i * cols + q]
        matrix[i * cols + p] = cosine * x - sine * y
        matrix[i * cols + q] = sine * x + cosine * y


def _jacobi_columns(
    mut matrix: List[Float64],
    mut vectors: List[Float64],
    rows: Int,
    cols: Int,
    squared_scale: Float64,
) raises:
    for _ in range(64):
        var rotated = False
        for p in range(cols):
            for q in range(p + 1, cols):
                var alpha: Float64 = 0
                var beta: Float64 = 0
                var gamma: Float64 = 0
                for i in range(rows):
                    var x = matrix[i * cols + p]
                    var y = matrix[i * cols + q]
                    alpha += x * x
                    beta += y * y
                    gamma += x * y
                if min(alpha, beta) <= 1e-30 * squared_scale or abs(
                    gamma
                ) <= 1e-14 * sqrt(alpha * beta):
                    continue
                var delta = beta - alpha
                var norm = sqrt(delta * delta + 4 * gamma * gamma)
                var tangent = (
                    2 * gamma / (delta + (norm if delta >= 0 else -norm))
                )
                var cosine = 1 / sqrt(1 + tangent * tangent)
                var sine = cosine * tangent
                _rotate(matrix, rows, cols, p, q, cosine, sine)
                _rotate(vectors, cols, cols, p, q, cosine, sine)
                rotated = True
        if not rotated:
            return
    raise Error("singular value decomposition did not converge")


def _complete_column(mut matrix: List[Float64], rows: Int, cols: Int, col: Int):
    # Pick the coordinate vector with the largest residual in the complement.
    var pivot = 0
    var best: Float64 = -1
    for i in range(rows):
        var residual: Float64 = 1
        for j in range(col):
            var value = matrix[i * cols + j]
            residual -= value * value
        if residual > best:
            pivot = i
            best = residual
    matrix[pivot * cols + col] = 1
    for _ in range(2):
        for j in range(col):
            var dot: Float64 = 0
            for i in range(rows):
                dot += matrix[i * cols + j] * matrix[i * cols + col]
            for i in range(rows):
                matrix[i * cols + col] -= dot * matrix[i * cols + j]
    var squared: Float64 = 0
    for i in range(rows):
        var value = matrix[i * cols + col]
        squared += value * value
    var norm = sqrt(squared)
    for i in range(rows):
        matrix[i * cols + col] /= norm


def _svd(
    input: List[Float32], offset: Int, m: Int, n: Int, full: Bool
) raises -> Tuple[List[Float64], List[Float64], List[Float64]]:
    var rows = max(m, n)
    var cols = min(m, n)
    var matrix = List[Float64](capacity=rows * cols)
    var squared_scale: Float64 = 0
    for i in range(rows):
        for j in range(cols):
            var index = i * n + j if m >= n else j * n + i
            var value = _finite(input[offset + index])
            matrix.append(value)
            squared_scale += value * value
    var vectors = _identity(cols)
    _jacobi_columns(matrix, vectors, rows, cols, squared_scale)

    var norms = List[Float64](length=cols, fill=0)
    var order = List[Int](capacity=cols)
    for j in range(cols):
        order.append(j)
        for i in range(rows):
            var value = matrix[i * cols + j]
            norms[j] += value * value
    var width = rows if full else cols
    var long_factor = List[Float64](length=rows * width, fill=0)
    var short_factor = List[Float64](length=cols * cols, fill=0)
    var singular = List[Float64](length=cols, fill=0)
    for j in range(width):
        if j >= cols:
            _complete_column(long_factor, rows, width, j)
            continue
        var best = j
        for k in range(j + 1, cols):
            if norms[order[k]] > norms[order[best]]:
                best = k
        var source = order[best]
        order[best] = order[j]
        order[j] = source
        for i in range(cols):
            var target = j * cols + i if m >= n else i * cols + j
            short_factor[target] = vectors[i * cols + source]
        if norms[source] <= 1e-30 * squared_scale:
            _complete_column(long_factor, rows, width, j)
        else:
            singular[j] = sqrt(norms[source])
            for i in range(rows):
                long_factor[i * width + j] = (
                    matrix[i * cols + source] / singular[j]
                )
    if m >= n:
        return (long_factor^, singular^, short_factor^)
    var transposed = List[Float64](capacity=rows * width)
    for j in range(width):
        for i in range(rows):
            transposed.append(long_factor[i * width + j])
    return (short_factor^, singular^, transposed^)
