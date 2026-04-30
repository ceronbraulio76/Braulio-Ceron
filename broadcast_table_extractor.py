"""
Programa para extraer datos de tablas en imágenes PNG de broadcast
Utiliza OCR (Tesseract) y procesamiento de imágenes para identificar filas y columnas
"""

import cv2
import numpy as np
import pytesseract
from PIL import Image
import pandas as pd
import json
import os
from pytesseract import Output
import sys

class BroadcastTableExtractor:
    """Clase para extraer tablas de imágenes de broadcast"""
    
    def __init__(self, image_path):
        """
        Inicializa el extractor con una ruta de imagen
        
        Args:
            image_path (str): Ruta a la imagen PNG
        """
        self.image_path = image_path
        self.image = None
        self.gray = None
        self.rows_data = []
        self.columns = []
        
    def load_image(self):
        """Carga la imagen en memoria"""
        if not os.path.exists(self.image_path):
            raise FileNotFoundError(f"La imagen no existe: {self.image_path}")
        
        self.image = cv2.imread(self.image_path)
        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        print(f"✓ Imagen cargada: {self.image_path}")
        return self.image
    
    def detect_table_structure(self):
        """
        Detecta la estructura de filas y columnas en la tabla
        Utiliza análisis de bordes y contornos
        """
        # Aplicar threshold para obtener imagen binaria
        _, binary = cv2.threshold(self.gray, 150, 255, cv2.THRESH_BINARY_INV)
        
        # Detectar líneas horizontales (filas)
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (100, 1))
        horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
        
        # Detectar líneas verticales (columnas)
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 100))
        vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel, iterations=2)
        
        # Combinar líneas horizontales y verticales
        table_structure = cv2.addWeighted(horizontal, 0.5, vertical, 0.5, 0.0)
        
        print("✓ Estructura de tabla detectada")
        return table_structure, horizontal, vertical
    
    def find_table_region(self):
        """
        Encuentra la región de la tabla en la imagen
        Retorna las coordenadas de la región
        """
        _, binary = cv2.threshold(self.gray, 150, 255, cv2.THRESH_BINARY)
        
        # Encontrar contornos
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        # Obtener el contorno más grande (probablemente la tabla)
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        print(f"✓ Región de tabla encontrada: x={x}, y={y}, ancho={w}, alto={h}")
        return (x, y, w, h)
    
    def extract_text_with_coordinates(self):
        """
        Extrae texto y sus coordenadas usando Tesseract OCR
        Retorna un diccionario con la información de cada elemento de texto
        """
        print("\n⏳ Procesando OCR (esto puede tomar unos segundos)...")
        
        d = pytesseract.image_to_data(self.image, output_type=Output.DICT, lang='spa')
        
        text_elements = []
        for i in range(len(d['text'])):
            if int(d['conf'][i]) > 30:  # Confianza mínima de 30%
                element = {
                    'text': d['text'][i],
                    'x': d['left'][i],
                    'y': d['top'][i],
                    'w': d['width'][i],
                    'h': d['height'][i],
                    'conf': d['conf'][i]
                }
                text_elements.append(element)
        
        print(f"✓ {len(text_elements)} elementos de texto extraídos")
        return text_elements
    
    def organize_by_rows_and_columns(self, text_elements):
        """
        Organiza los elementos de texto en filas y columnas
        Basándose en las coordenadas Y (filas) y X (columnas)
        """
        if not text_elements:
            return {}
        
        # Agrupar por coordenada Y (filas)
        rows_dict = {}
        y_tolerance = 15  # Tolerancia para considerar elementos en la misma fila
        
        for element in text_elements:
            y = element['y']
            
            # Buscar fila existente
            found_row = False
            for row_y in rows_dict.keys():
                if abs(y - row_y) < y_tolerance:
                    rows_dict[row_y].append(element)
                    found_row = True
                    break
            
            if not found_row:
                rows_dict[y] = [element]
        
        # Ordenar elementos dentro de cada fila por coordenada X
        organized_rows = []
        for y in sorted(rows_dict.keys()):
            row_elements = sorted(rows_dict[y], key=lambda x: x['x'])
            organized_rows.append(row_elements)
        
        print(f"✓ Datos organizados en {len(organized_rows)} filas")
        return organized_rows
    
    def extract_table_data(self, organized_rows):
        """
        Extrae los datos de la tabla desde las filas organizadas
        Retorna una lista de diccionarios con los datos
        """
        table_data = []
        
        # Identificar columnas basándose en la primera fila (cabecera)
        if not organized_rows:
            return []
        
        # Detectar posiciones de columnas
        column_positions = []
        if organized_rows:
            for element in organized_rows[0]:
                column_positions.append({
                    'x': element['x'],
                    'text': element['text']
                })
        
        # Procesar cada fila de datos
        for row_elements in organized_rows[1:]:  # Saltar cabecera
            row_data = {}
            x_tolerance = 30  # Tolerancia para asignar texto a columnas
            
            for col_pos in column_positions:
                col_x = col_pos['x']
                col_name = col_pos['text']
                
                # Buscar elemento de texto que pertenezca a esta columna
                col_text = []
                for element in row_elements:
                    if abs(element['x'] - col_x) < x_tolerance:
                        col_text.append(element['text'])
                
                row_data[col_name] = ' '.join(col_text) if col_text else ''
            
            if any(row_data.values()):  # Solo agregar si hay datos
                table_data.append(row_data)
        
        print(f"✓ {len(table_data)} filas de datos extraídas")
        return table_data
    
    def process(self):
        """
        Ejecuta el proceso completo de extracción
        Retorna los datos de la tabla
        """
        print("=" * 70)
        print("EXTRACTOR DE TABLAS DE BROADCAST")
        print("=" * 70)
        
        # Paso 1: Cargar imagen
        self.load_image()
        
        # Paso 2: Detectar estructura de tabla
        self.detect_table_structure()
        
        # Paso 3: Encontrar región de tabla
        self.find_table_region()
        
        # Paso 4: Extraer texto con OCR
        text_elements = self.extract_text_with_coordinates()
        
        # Paso 5: Organizar por filas y columnas
        organized_rows = self.organize_by_rows_and_columns(text_elements)
        
        # Paso 6: Extraer datos de la tabla
        table_data = self.extract_table_data(organized_rows)
        
        print("=" * 70)
        return table_data, organized_rows
    
    def save_to_csv(self, data, output_path='broadcast_table.csv'):
        """Guarda los datos en formato CSV"""
        if not data:
            print("⚠ No hay datos para guardar")
            return
        
        df = pd.DataFrame(data)
        df.to_csv(output_path, index=False, encoding='utf-8')
        print(f"✓ Datos guardados en CSV: {output_path}")
    
    def save_to_json(self, data, output_path='broadcast_table.json'):
        """Guarda los datos en formato JSON"""
        if not data:
            print("⚠ No hay datos para guardar")
            return
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"✓ Datos guardados en JSON: {output_path}")
    
    def save_to_excel(self, data, output_path='broadcast_table.xlsx'):
        """Guarda los datos en formato Excel"""
        if not data:
            print("⚠ No hay datos para guardar")
            return
        
        df = pd.DataFrame(data)
        df.to_excel(output_path, index=False)
        print(f"✓ Datos guardados en Excel: {output_path}")
    
    def print_table(self, data):
        """Imprime la tabla en formato legible en consola"""
        if not data:
            print("⚠ No hay datos para mostrar")
            return
        
        df = pd.DataFrame(data)
        print("\n" + "=" * 150)
        print("TABLA EXTRAÍDA")
        print("=" * 150)
        print(df.to_string())
        print("=" * 150)


def main():
    """Función principal"""
    
    # Ruta de la imagen (cambiar según sea necesario)
    image_path = 'broadcast_image.png'
    
    # Verificar si se proporciona una ruta como argumento
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    
    # Verificar dependencias
    print("\n🔍 Verificando dependencias...")
    try:
        import cv2
        import pytesseract
        import pandas
        print("✓ Todas las dependencias están instaladas")
    except ImportError as e:
        print(f"✗ Falta instalar: {e}")
        print("\nInstala las dependencias con:")
        print("  pip install opencv-python pytesseract pillow pandas openpyxl")
        print("\nTambién necesitas instalar Tesseract OCR:")
        print("  Windows: https://github.com/UB-Mannheim/tesseract/wiki")
        print("  Linux: sudo apt-get install tesseract-ocr")
        print("  macOS: brew install tesseract")
        return
    
    try:
        # Crear instancia del extractor
        extractor = BroadcastTableExtractor(image_path)
        
        # Procesar imagen
        table_data, organized_rows = extractor.process()
        
        # Mostrar tabla
        extractor.print_table(table_data)
        
        # Guardar en diferentes formatos
        print("\n💾 Guardando datos...")
        extractor.save_to_csv(table_data)
        extractor.save_to_json(table_data)
        extractor.save_to_excel(table_data)
        
        print("\n✅ Proceso completado exitosamente")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
