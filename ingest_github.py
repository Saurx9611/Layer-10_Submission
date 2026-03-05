import requests
from typing import List, Dict
# Import the schema we just built
from ontology import Evidence, Entity, Claim 

GITHUB_API_URL = "https://api.github.com/repos/pandas-dev/pandas/issues"

def fetch_recent_issues(limit: int = 10) -> List[Dict]:
    """Fetches recent issues and their text bodies from the public repository."""
    print(f"Fetching top {limit} issues from pandas-dev/pandas...")
    
    # We use state=all to capture issues that have undergone state changes (Open -> Closed)
    params = {"state": "all", "per_page": limit}
    response = requests.get(GITHUB_API_URL, params=params)
    
    if response.status_code == 200:
        return response.json()
    else:
        print(f"Failed to fetch data: {response.status_code}")
        return []

if __name__ == "__main__":
    issues = fetch_recent_issues(5)
    for issue in issues:
        print(f"ID: {issue['number']} | Title: {issue['title']} | State: {issue['state']}")
        # The next step will be passing issue['body'] into an LLM for extraction!