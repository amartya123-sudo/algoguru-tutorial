import numpy

def validate(namespace):
    annotated = namespace.get("annotated")

    assert annotated is not None, "Create a variable named annotated."
    assert isinstance(annotated, numpy.ndarray), "annotated should be a numpy ndarray."
    assert annotated.ndim == 3, "annotated should be a 3D image array."

    return "Awesome! Bounding boxes visualized."
