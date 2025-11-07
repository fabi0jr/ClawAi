import cv2
import threading
import time
import json
import pika
from ultralytics import YOLO
from flask import Flask, Response, jsonify
import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.append(project_root)
import config.settings as settings

# --- Configuração da IA ---
MODEL_PATH = settings.MODEL_PATH # 2. Usa a configuração
VIDEO_STREAM_URL = settings.CAPTURE_SERVICE_URL

# --- Configuração do RabbitMQ ---
RABBITMQ_HOST = settings.RABBITMQ_HOST
QUEUE_NAME = settings.RABBITMQ_QUEUE

# --- Configuração da Lógica de Tracking ---
ZONA_DE_DECISAO_X = settings.ZONA_DE_DECISAO_X

# Set para armazenar os IDs dos objetos que já tiveram decisão enviada
ids_ja_processados = set()

# Variáveis globais para a API Web (para monitoramento)
latest_annotated_frame = None
latest_detections = []
data_lock = threading.Lock()

# --- Função de Publicação (Nosso novo "Controle de Hardware") ---
def publicar_decisao(channel, decisao_json):
    """Publica uma decisão na fila do RabbitMQ."""
    try:
        channel.basic_publish(
            exchange='',
            routing_key=QUEUE_NAME,
            body=decisao_json,
            properties=pika.BasicProperties(
                delivery_mode=2, 
            ))
        print(f" [x] Publicado: {decisao_json}")
    except Exception as e:
        print(f"Erro ao publicar no RabbitMQ: {e}")

# --- Thread de Inferência e Tracking ---
def inference_tracking_loop():
    global latest_annotated_frame, latest_detections, ids_ja_processados

    # Conecta ao RabbitMQ
    try:
        connection = pika.BlockingConnection(pika.ConnectionParameters(host=RABBITMQ_HOST))
        channel = connection.channel()
        channel.queue_declare(queue=QUEUE_NAME, durable=True) # Garante que a fila exista e seja durável
        print("Conectado ao RabbitMQ com sucesso.")
    except Exception as e:
        print(f"Erro fatal: Não foi possível conectar ao RabbitMQ em {RABBITMQ_HOST}. Encerrando thread.")
        print(e)
        return

    model = YOLO(MODEL_PATH)
    video_capture = cv2.VideoCapture(VIDEO_STREAM_URL)

    while True:
        success, frame = video_capture.read()
        if not success:
            time.sleep(1)
            continue
            
        # --- MUDANÇA PRINCIPAL: Usando .track() ---
        # persist=True diz ao YOLO para lembrar dos IDs entre frames
        results = model.track(frame, persist=True, conf=0.5, verbose=False)
        
        annotated_frame = results[0].plot() # Desenha o frame com IDs
        detections_this_frame = []
        
        if results[0].boxes.id is not None:
            # Extrai os dados de tracking
            boxes = results[0].boxes.xyxy.cpu()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            confs = results[0].boxes.conf.cpu().tolist()
            clss = results[0].boxes.cls.int().cpu().tolist()

            for box, track_id, conf, cls_id in zip(boxes, track_ids, confs, clss):
                # Calcula o centro do objeto
                center_x = int((box[0] + box[2]) / 2)
                center_y = int((box[1] + box[3]) / 2)
                class_name = model.names[cls_id]
                
                detections_this_frame.append(f"ID {track_id}: {class_name} ({conf:.2f})")

                if center_x > ZONA_DE_DECISAO_X and track_id not in ids_ja_processados:
                    
                    decisao = settings.DECISION_MAP.get(class_name, "nenhuma")
                    
                    if decisao != "nenhuma":
                        mensagem = {
                            "track_id": track_id,
                            "objeto_detectado": class_name,
                            "decisao_direcao": decisao,
                            "timestamp": time.time()
                        }
                        
                        publicar_decisao(channel, json.dumps(mensagem))
                        
                        ids_ja_processados.add(track_id)

        with data_lock:
            latest_detections = detections_this_frame
            ret, buffer = cv2.imencode('.jpg', annotated_frame)
            if ret:
                latest_annotated_frame = buffer.tobytes()
                
    connection.close()

# --- API Web (Para Monitoramento - Sem alterações) ---
app = Flask(__name__)

@app.route('/api/detections')
def get_detections():
    """Endpoint que fornece os dados de detecção em formato JSON."""
    with data_lock:
        return jsonify(latest_detections)

def generate_annotated_stream():
    """Gera o fluxo de vídeo com as anotações da IA."""
    global latest_annotated_frame
    while True:
        with data_lock:
            if latest_annotated_frame is None:
                time.sleep(0.01) # Espera se não houver frame
                continue
            frame_bytes = latest_annotated_frame
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.05) # Limita a taxa de frames

@app.route('/video_feed_annotated')
def video_feed_annotated():
    """Endpoint que serve o fluxo de vídeo processado pela IA."""
    return Response(generate_annotated_stream(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# --- Ponto de Entrada Principal ---
if __name__ == '__main__':
    # 1. Iniciar o "Classificador e Publicador" de IA (em um thread)
    inference_thread = threading.Thread(target=inference_tracking_loop, daemon=True)
    inference_thread.start()
    print("IA: Loop de inferência e tracking ATIVADO.")

    # 2. Iniciar a API Web de Monitoramento (no thread principal)
    print("WEB: Iniciando API Flask em http://0.0.0.0:5002")
    app.run(host=settings.INFERENCE_API_HOST, port=settings.INFERENCE_API_PORT)