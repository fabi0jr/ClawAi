import cv2
from flask import Flask, Response

app = Flask(__name__)

# Tente usar a melhor API disponível para a câmera para performance
# Pode ser cv2.CAP_DSHOW em Windows, ou cv2.CAP_V4L2 em Linux
video_capture = cv2.VideoCapture(0) 

def generate_frames():
    """Lê frames da câmera e os converte para o formato MJPEG."""
    while True:
        success, frame = video_capture.read()
        if not success:
            print("Erro ao capturar frame da câmera. Tentando novamente...")
            continue
        else:
            # Codifica o frame para JPEG
            ret, buffer = cv2.imencode('.jpg', frame)
            if not ret:
                continue
            frame_bytes = buffer.tobytes()
            # Yield o frame no formato que o browser/cliente entende
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    """Endpoint que serve o fluxo de vídeo."""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    # Rode em 0.0.0.0 para ser acessível na rede local pela equipe de web e outros serviços
    app.run(host='0.0.0.0', port=5001, threaded=True)