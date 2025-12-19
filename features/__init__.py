"""Feature extraction modules."""
from .hog import HOGExtractor
from .color_texture import ColorTextureExtractor

__all__ = ['HOGExtractor', 'ColorTextureExtractor']
