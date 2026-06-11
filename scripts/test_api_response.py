# -*- coding: utf-8 -*-
import requests
import json
import os

def main():
    url = "http://127.0.0.1:8000/api/v1/measure"
    script_dir = os.path.dirname(os.path.abspath(__file__))
    img_path = os.path.abspath(os.path.join(script_dir, "..", "object_dataset", "images", "val", "aug_sess_1779860439140_3ugk_121.jpg"))
    
    if not os.path.exists(img_path):
        print(f"Error: Image not found at {img_path}")
        return
        
    print(f"Sending POST request to {url} with image: {os.path.basename(img_path)}")
    
    files = {
        "file": (os.path.basename(img_path), open(img_path, "rb"), "image/jpeg")
    }
    data = {
        "mode": "card_calibration",
        "ruler_type": "Business_Card"
    }
    
    try:
        response = requests.post(url, files=files, data=data)
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            res_json = response.json()
            # scratch 폴더 생성
            scratch_dir = os.path.abspath(os.path.join(script_dir, "..", "scratch"))
            os.makedirs(scratch_dir, exist_ok=True)
            output_file = os.path.join(scratch_dir, "api_response.json")
            
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(res_json, f, indent=2, ensure_ascii=False)
                
            print(f"Success! Response JSON saved to {output_file}")
        else:
            print(f"Request failed with: {response.text}")
    except Exception as e:
        print(f"Error during request: {e}")

if __name__ == '__main__':
    main()
