# Student Research & Survey Analysis Dashboard

An open educational Streamlit application for university students exploring survey data, descriptive statistics, correlation, regression and independent-group comparisons. It includes a reproducible synthetic practice dataset and supports anonymised CSV uploads.

Developed as an educational resource by [The Academic Papers UK](https://www.theacademicpapers.co.uk/).

## Features
- Data quality review, including missing values and exact duplicate counts
- Descriptive statistics and interactive distribution charts
- Pearson and Spearman correlation; simple linear regression
- Welch independent-samples t-test with confidence interval for the mean difference
- CSV exports and a research methodology guide

## Run locally
Use Python 3.11 or 3.12.

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Create a GitHub repository named `student-research-survey-dashboard`. Make it public if you want the app and source to be publicly accessible.
2. Upload the extracted project files to the repository root, including the `.streamlit` folder.
3. Visit [Streamlit Community Cloud](https://share.streamlit.io/) and connect your GitHub account.
4. Create an app using your repository, branch (`main` by default), and entrypoint `app.py`.
5. Optionally choose an available subdomain, such as `student-research-dashboard`, select Python 3.11 or 3.12 in advanced settings if needed, and deploy.
6. Verify the app in a signed-out browser and test the example dataset, CSV upload and downloads.

Official deployment guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Test
```bash
python -m unittest discover -s tests -v
```

## Educational use
Practice data are synthetic. Only upload anonymised, authorised data; never upload confidential participant records. Results support learning and should not be treated as a substitute for a sound research method. This software is provided for educational purposes without any guarantee of fitness for research decisions.
