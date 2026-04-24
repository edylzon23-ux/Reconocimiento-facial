import cv2
import face_recognition as fr
import os
import numpy
import datetime
#crear base de datos
ruta = "Empleados"
mis_img = []
nombre_empleados = []
lista_empleados = os.listdir(ruta)

for nombre in lista_empleados:
    ruta_imagen = os.path.join(ruta, nombre)
    imagen_actual = cv2.imread(ruta_imagen)
    if imagen_actual is None:
        continue
    mis_img.append(imagen_actual)
    nombre_empleados.append(os.path.splitext(nombre)[0])

print(nombre_empleados)

#codificar img
def codificar(imagenes):
    #crear una lista nueva
    lista_codificada = []
    #pasar todas las img a rgb
    for imagen in imagenes:
        imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
        #codifiar
        codificaciones = fr.face_encodings(imagen)
        if not codificaciones:
            continue
        codificado = codificaciones[0]
        #agregar a la lista
        lista_codificada.append(codificado)
    # devolver lista codificada
    return lista_codificada

#registrar los ingresos
def registrar_ingresos(persona):
    f=open("registro.csv","r+")
    lista_datos=f.readlines()
    nombres_registros=[]
    for linea in lista_datos:
        ingreso=linea.split()
        if ingreso:
            nombres_registros.append(ingreso[0])

    if persona not in nombres_registros:
        ahora=datetime.datetime.now()
        string_ahora=ahora.strftime("%H:%M:%S")
        f.writelines(f"\n{persona} ,{string_ahora}")

lista_empleados_codificada=codificar(mis_img)
#tomar una imagen de camara web
captura=cv2.VideoCapture(0,cv2.CAP_DSHOW)
#leer imagen de la camara
exito,imagen01=captura.read()
if not exito :
    print("no se ha podido tomar la captura")
else:
    #reconocer cara en captura
    cara_captura=fr.face_locations(imagen01,)
    #codificar cara capturada
    cara_captura_codificada=fr.face_encodings(imagen01,cara_captura)
    #buscar coincidencias
    for caracodif,caraubic in zip(cara_captura_codificada,cara_captura):
        coincidencias=fr.compare_faces(lista_empleados_codificada,caracodif)
        distancias=fr.face_distance(lista_empleados_codificada,caracodif)

        print(distancias)
        indice_coincidencia=numpy.argmin(distancias)
        #mostrar coincidencias si las hay
        if distancias[indice_coincidencia] >0.6:
            print("no coincide con ninguno de nuestros empleados")
        else:
            #buscar el nombre de empleados
            nombre=nombre_empleados[indice_coincidencia]
            y1,x2,y2,x1=caraubic
            cv2.rectangle(imagen01,(x1,y1),(x2,y2),(0,255,0),2)
            cv2.rectangle(imagen01,(x1,y2-35),(x2,y2),(0,255,0),cv2.FILLED)
            cv2.putText(imagen01,nombre,(x1+6,y2-6),cv2.FONT_HERSHEY_COMPLEX,1,(255,255,255),2)
            
            registrar_ingresos(nombre)

            #mostrar la imagen obtenida
            cv2.imshow("imagen web",imagen01)
            #mantener ventana abierta
            cv2.waitKey(0)
