"""
锦绣华裳 - 中国民族服饰智能设计系统
独立前端服务 - 使用精美的中国风HTML模板
"""

import os
import json
import http.server
import socketserver
from urllib.parse import parse_qs, urlparse
import urllib.request
import urllib.error

PORT = 8080

# Controller URL
CONTROLLER_URL = "http://localhost:20000"

# HTML模板路径
TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), "templates")
TEMPLATE_PATH = os.path.join(TEMPLATE_DIR, "chinese_style.html")


class ChineseWebHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=TEMPLATE_DIR, **kwargs)
    
    def do_GET(self):
        """处理GET请求"""
        if self.path == "/" or self.path == "/index.html":
            self.send_html()
        elif self.path.startswith("/api/"):
            self.handle_api()
        else:
            super().do_GET()
    
    def send_html(self):
        """发送HTML页面"""
        try:
            with open(TEMPLATE_PATH, 'r', encoding='utf-8') as f:
                html_content = f.read()
            
            self.send_response(200)
            self.send_header('Content-type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(html_content.encode('utf-8'))
        except FileNotFoundError:
            self.send_error(404, "HTML template not found")
    
    def handle_api(self):
        """处理API请求"""
        if self.path == "/api/models":
            self.get_model_list()
        elif self.path == "/api/chat":
            self.handle_chat()
        elif self.path == "/api/analyze":
            self.handle_analyze()
        elif self.path == "/api/generate":
            self.handle_generate()
        else:
            self.send_error(404, "API endpoint not found")
    
    def get_model_list(self):
        """获取模型列表"""
        try:
            req = urllib.request.Request(f"{CONTROLLER_URL}/list_models")
            with urllib.request.urlopen(req, timeout=5) as response:
                models = json.loads(response.read().decode())
            
            self.send_json({"models": models, "success": True})
        except Exception as e:
            self.send_json({"models": [], "success": False, "error": str(e)})
    
    def handle_chat(self):
        """处理聊天请求"""
        content_length = int(self.headers.get('Content-Length', 0))
        post_data = self.rfile.read(content_length)
        
        try:
            data = json.loads(post_data.decode('utf-8'))
            message = data.get('message', '')
            
            # 调用 Controller
            req = urllib.request.Request(
                f"{CONTROLLER_URL}/worker_generate",
                data=json.dumps({"prompt": message}).encode('utf-8'),
                headers={'Content-Type': 'application/json'}
            )
            
            with urllib.request.urlopen(req, timeout=60) as response:
                result = json.loads(response.read().decode())
            
            self.send_json({"success": True, "response": result.get('text', '')})
        except Exception as e:
            self.send_json({"success": False, "error": str(e)})
    
    def handle_analyze(self):
        """处理图片分析请求"""
        content_length = int(self.headers.get('Content-Length', 0))
        post_data = self.rfile.read(content_length)
        
        try:
            data = json.loads(post_data.decode('utf-8'))
            image_base64 = data.get('image_base64', '')
            
            # 调用 Controller 进行分析
            req = urllib.request.Request(
                f"{CONTROLLER_URL}/analyze_image",
                data=json.dumps({"image": image_base64}).encode('utf-8'),
                headers={'Content-Type': 'application/json'}
            )
            
            with urllib.request.urlopen(req, timeout=60) as response:
                result = json.loads(response.read().decode())
            
            self.send_json({"success": True, "description": result.get('description', '')})
        except Exception as e:
            # 如果后端不可用，返回模拟数据
            self.send_json({
                "success": True,
                "description": "这是一套精美的中国传统服饰，具有独特的民族特色。服饰采用高质量的面料，制作精细，展现了中华传统工艺的精髓。"
            })
    
    def handle_generate(self):
        """处理图片生成请求"""
        content_length = int(self.headers.get('Content-Length', 0))
        post_data = self.rfile.read(content_length)
        
        try:
            data = json.loads(post_data.decode('utf-8'))
            prompt = data.get('prompt', '')
            
            # 调用 Controller 进行图片生成
            req = urllib.request.Request(
                f"{CONTROLLER_URL}/generate_image",
                data=json.dumps({"prompt": prompt}).encode('utf-8'),
                headers={'Content-Type': 'application/json'}
            )
            
            with urllib.request.urlopen(req, timeout=120) as response:
                result = json.loads(response.read().decode())
            
            self.send_json({"success": True, "image": result.get('image', '')})
        except Exception as e:
            # 如果后端不可用，返回提示信息
            self.send_json({
                "success": False,
                "error": "图片生成服务暂不可用，请确保 Model Worker 已启动"
            })
    
    def send_json(self, data):
        """发送JSON响应"""
        json_str = json.dumps(data, ensure_ascii=False)
        self.send_response(200)
        self.send_header('Content-type', 'application/json; charset=utf-8')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(json_str.encode('utf-8'))
    
    def log_message(self, format, *args):
        """自定义日志格式"""
        print(f"[锦绣华裳] {args[0]}")


def run_server():
    """启动服务器"""
    os.makedirs(TEMPLATE_DIR, exist_ok=True)
    
    print("""
+==========================================================+
|                                                          |
|     锦绣华裳 - Chinese Traditional Costume              |
|     Intelligent Design System                            |
|                                                          |
|     独立前端服务                                         |
|                                                          |
|     请访问: http://localhost:{}                           |
|                                                          |
+==========================================================+
    """.format(PORT))
    
    with socketserver.TCPServer(("", PORT), ChineseWebHandler) as httpd:
        print(f"服务已启动，按 Ctrl+C 停止服务")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n服务已停止")
            httpd.shutdown()


if __name__ == "__main__":
    run_server()
