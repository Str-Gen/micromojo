from mojograd import GPU


def supports_float64(device: Optional[GPU]) -> Bool:
    """Select the FP64 storage cases for this replay device."""
    if case .Some(gpu) = device:
        return gpu.api() != "metal"
    return True
