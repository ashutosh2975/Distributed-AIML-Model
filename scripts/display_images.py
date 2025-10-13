import pydicom
import matplotlib.pyplot as plt
import os

def display_dicom_image(dicom_path):
    """Reads and displays a DICOM (.dcm) image."""
    # Load DICOM file
    dicom_data = pydicom.dcmread(dicom_path)

    # Extract pixel array
    image_array = dicom_data.pixel_array

    # Show image
    plt.imshow(image_array, cmap=plt.cm.gray)
    plt.title(f"Patient ID: {dicom_data.PatientID}")
    plt.axis('off')
    plt.show()

# Example usage
if __name__ == "__main__":
    # Path to the folder containing .dcm files
    dicom_folder = "D:/Projects/dai/data/subset_data/series/1.2.826.0.1.3680043.8.498.10098743283291956051221530305664415374"

    # Loop through and display all DICOM images in the folder
    for file_name in os.listdir(dicom_folder):
        if file_name.lower().endswith(".dcm"):
            file_path = os.path.join(dicom_folder, file_name)
            print(f"Displaying: {file_path}")
            display_dicom_image(file_path)
