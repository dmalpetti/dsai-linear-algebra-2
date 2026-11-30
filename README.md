# Linear Algebra 2 — DSAI, SUPSI

Python code for the course **Linear Algebra 2** of the Bachelor in **Data Science and Artificial Intelligence (DSAI)** at SUPSI: the Jupyter notebooks used in class, and the Python template you will also find at the tests.

## Contents

- `N.M - *.ipynb`: the notebooks used in class, named after the section N.M of the Syllabus they refer to (e.g. `1.4 - Eigenspaces.ipynb` goes with Section 1.4), so that they are listed in the order of the course. For now, the notebooks of Chapters 1 to 4. The notebooks of the next chapters will be added during the course.
- `linear_algebra_exam_template.py`: the Python template available during the tests, in the VS Code environment of Safe Exam Browser.
- `plot2d_utils.py`, `plot3d_utils.py`: small functions to draw axes, lines, planes and vectors, used by the notebooks. Keep them in the same folder as the notebooks.
- `ode_utils.py`: the videos of the solutions of systems of differential equations, made with manim, used by the notebook of Section 3.7. Keep it in the same folder as the notebooks.
- `svd_utils.py`: the functions that load color images, compute their SVD and draw the figures of the notebook on the paintings of Section 4.5. Keep it in the same folder as the notebooks.

## Requirements

Python 3 with the packages

```
pip install sympy numpy scipy plotly nbformat ipykernel
```

The animations of `3.7 - Behaviour of the solutions.ipynb` also need [manim](https://www.manim.community):

```
pip install manim
```

The notebooks of Section 4.5 also need matplotlib, seaborn and pillow:

```
pip install matplotlib seaborn pillow
```

On macOS, first install cairo with Homebrew (`brew install cairo pkg-config`), or install manim with conda (`conda install -c conda-forge manim`).

Open the notebooks with VS Code (with the Jupyter extension) or with Jupyter, and run the cells from top to bottom.
