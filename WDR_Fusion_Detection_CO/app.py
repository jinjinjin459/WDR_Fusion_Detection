from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import requests
import os

app = Flask(__name__, static_folder='.')
CORS(app)  # 모든 도메인에서 CORS 허용

API_KEY = 'AIzaSyDyxqn-f_WOLvHRDKS7qwLcF7ANKkdAj8E'
MODEL = 'gemini-1.5-flash'
URL = f'https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={API_KEY}'

@app.route('/')
def index():
    return send_from_directory('.', '한의학.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.json
    prompt = data.get('prompt', '')
    if not prompt:
        return jsonify({'error': 'No prompt provided'}), 400

    full_prompt = f'''당신은 한의학 전문가입니다. 사용자의 질문에 대해 다음과 같은 형식으로 답변하세요:
- 주장카드: 주요 주장과 맥락 요약
- 인용: 관련 본초경 문헌에서 구절 선택, 맥락 설명, 사용자 언어로 이해하기 쉽게 설명
- 인용 클릭 시 본문 보기, 하이라이트, 더보기 기능 (텍스트로 설명)

질문: {prompt}'''

    payload = {
        'contents': [{
            'parts': [{'text': full_prompt}]
        }]
    }

    try:
        response = requests.post(URL, json=payload)
        response.raise_for_status()
        result = response.json()
        ai_text = result['candidates'][0]['content']['parts'][0]['text']
        return jsonify({'response': ai_text})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)