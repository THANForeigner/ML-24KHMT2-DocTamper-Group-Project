# Document forgery detection website

Implementation is planned. Add the chosen framework and verified setup/run
instructions when the website is implemented.

The website should accept document images and display actual model predictions
with an overlay or mask, identifying which checkpoint produced the result.
Define supported input formats and size limits explicitly. DTD's JPEG/DCT
preprocessing must be consistent with the evaluated model.

When inference is implemented, extract the model loading, preprocessing, and
prediction code shared with the notebooks into `src/doctamper/`. Do not duplicate
training code in the website. No framework or empty Python package is added yet.

Document the intended users, practical contribution, and measured evidence such
as processing latency or task success. A model upload interface alone does not
fulfill the assignment's application contribution requirements.
