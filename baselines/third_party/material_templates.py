"""Prompt templates written for materials, for PartMaterialCATSeg's material branch
(MODEL.MATERIAL.PROMPT_TEMPLATES "material").

CLIP's 80 ImageNet templates (imagenet_templates.py) were written for object classes: "a sculpture
of a {}.", "a photo of many {}." read oddly for a material ("a photo of many opaque plastic."). These
describe surfaces, textures and things made of a material, under the same kinds of variation the
ImageNet set covers (image quality, lighting, viewpoint, condition, context).

Exactly 80, like the ImageNet set: the material branch's first learned layer (conv_material) has
one input channel per template and is initialised from the part branch's conv1, which has 80.
"""

MATERIAL_TEMPLATES = [
    # the material itself
    "a photo of {}.",
    "a close-up photo of {}.",
    "a macro photo of {}.",
    "a detailed photo of {}.",
    "a photo of the material {}.",
    "a close-up photo of the material {}.",
    "the material {}.",
    "an image of {}.",
    "a picture of {}.",
    "a snapshot of {}.",
    # surface and texture
    "a photo of a {} surface.",
    "a close-up photo of a {} surface.",
    "a {} surface.",
    "a surface made of {}.",
    "the texture of {}.",
    "a close-up of the texture of {}.",
    "a photo of a {} texture.",
    "a {} texture.",
    "a {} pattern.",
    "this surface is {}.",
    # things made of it
    "a photo of something made of {}.",
    "a photo of an object made of {}.",
    "a photo of a thing made of {}.",
    "an object made of {}.",
    "something made of {}.",
    "this is made of {}.",
    "a photo of a {} object.",
    "a {} object.",
    "a photo of a household object made of {}.",
    "a photo of a tabletop object made of {}.",
    "a photo of a container made of {}.",
    "a photo of a tool made of {}.",
    "a hand holding something made of {}.",
    "a {} item on a table.",
    # a region of it
    "a piece of {}.",
    "a photo of a piece of {}.",
    "a patch of {}.",
    "a swatch of {}.",
    "a material sample of {}.",
    "a photo of a small area of {}.",
    "a photo of a large area of {}.",
    "a region of {} in a photo.",
    "a segment of {} in an image.",
    "a photo where the material is {}.",
    # image quality
    "a high resolution photo of {}.",
    "a low resolution photo of {}.",
    "a blurry photo of {}.",
    "a cropped photo of {}.",
    "a jpeg corrupted photo of {}.",
    "a bad photo of {}.",
    "a good photo of {}.",
    "a noisy photo of {}.",
    # lighting
    "a bright photo of {}.",
    "a dark photo of {}.",
    "a photo of {} in bright light.",
    "a photo of {} in dim light.",
    "a photo of {} under a lamp.",
    "a photo of {} in shadow.",
    # appearance and condition
    "a photo of shiny {}.",
    "a photo of matte {}.",
    "a photo of smooth {}.",
    "a photo of rough {}.",
    "a photo of clean {}.",
    "a photo of dirty {}.",
    "a photo of worn {}.",
    "a photo of new {}.",
    "a photo of old {}.",
    "a photo of wet {}.",
    "a photo of dry {}.",
    "a photo of colorful {}.",
    # viewpoint and context
    "a top-down photo of {}.",
    "a side view photo of {}.",
    "a photo of {} from far away.",
    "a photo of {} indoors.",
    "a photo of {} outdoors.",
    "a photo of {} on a table.",
    "a photo of {} in a kitchen.",
    "a photo of {} in a room.",
    "a photo of {} in a cluttered scene.",
    "a rendering of {}.",
]

assert len(MATERIAL_TEMPLATES) == 80, len(MATERIAL_TEMPLATES)
assert len(set(MATERIAL_TEMPLATES)) == 80
assert all(t.count("{}") == 1 for t in MATERIAL_TEMPLATES)
