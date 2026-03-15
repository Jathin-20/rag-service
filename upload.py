import requests

url = "http://localhost:8000/upload/hybrid/parallel"
file_path = r"C:\Users\kambala.jathin\Downloads\Faros_chatbot_testing_documents\Faros_chatbot_testing_documents\Faros_DCPS_Employee_Insurance_Benefits_Guide_2025-26 (2).pdf"

with open(file_path, 'rb') as f:
    files = {'file': f}
    data = {'collection_name': 'faros-documents'}
    print(f"Uploading {file_path} to {url}...")
    response = requests.post(url, files=files, data=data)
    
print(f"Status: {response.status_code}")
print(f"Response: {response.text}")
