# Phish Killer
This is a project to find malicious links based on some TBDF and a custom weighted DGA score of each url.

### Source of datasets used
1. https://tranco-list.eu/
2. https://www.phishtank.com/
3. https://phishstats.info/
 
### How to use:
1. Put preprocessed datasets containing urls and labels in `datasets/preprocessed` [`0` for legitimate, `1` for malicious]
2. Create a virtual environment and run `pip install requirements.txt`
3. Run `python3 utils/feature_extraction.py` to create a processed dataset in csv format.
4. Run from `main_all.ipynb` notebook 