import sys
print(sys.executable)
try:
    import numpy
    print(f"Numpy version: {numpy.__version__}")
    import pygame
    print(f"Pygame version: {pygame.ver}")
    print("Pygame imported successfully")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
