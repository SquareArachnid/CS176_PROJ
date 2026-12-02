### Installation Guide
First run `pip install -r requirements.txt` to install the prerequisite requirements

### Usage guide
+ Run `streamlit run app.py` to launch the application
+ The app should run locally at `http://localhost:8501/`
+ In the application, the user can either upload photos or use the device camera to capture an image of a handwritten math expression
+ Once the model is done extracting the LaTeX expression, the user can verify the result if it is correct. If not, the user can edit the resulting expression in the text box.
+ Pressing the solve button then "solves" the given LaTeX expression based on the setting:
	- Solve solves the equation
	- Derivative gets the derivative of the given expression
	- Integrate gets the integral of the given expression
	- Simplify simplifies the expression as much as possible
	- Auto: lets SymPy decide which setting to use based on the input

### Model Details
The model is a fine-tuned pix2tex model, trained on a smaller (50k images) subset of the [MathWriting](https://huggingface.co/datasets/deepcopy/MathWriting-human) dataset by Google. pix2tex is an OCR model consisting of a ViT transformer and Transformer decoder specialized in extracting LaTeX expressions from typeset images. However, since it is trained on typeset images, fine-tuning on a handwritten dataset like MathWriting was needed for this application. The model was trained on the subset for 10 epochs with a 1e-5 learning rate. 

### Evaluation Results
exact match percent: 7.4%
near exact match (<= 2 character difference): 15.6%
character error rate: 46.4%

### Limitations and Future Improvements
Low accuracy, using the full dataset and training for longer is likely to improve results
Multi-line and multi-equation support
Step-by-step solutions
Results are heavily dependent on handwriting, image quality, lighting, pen stroke size, etc.