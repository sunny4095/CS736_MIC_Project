from PIL import Image

# Load the image
img = Image.open('training_data/masks/001.png')

# Display the image (opens in default OS viewer)
print(img.size)