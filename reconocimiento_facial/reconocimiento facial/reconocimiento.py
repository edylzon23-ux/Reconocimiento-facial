import cv2
import face_recognition as fr

#cargar imagen
foto_control=fr.load_image_file("FotoA.jpg")
foto_Prueba=fr.load_image_file("FotoB.jpg")

#pasar imagen a rgb
foto_control=cv2.cvtColor(foto_control,cv2.COLOR_BGR2RGB)
foto_Prueba=cv2.cvtColor(foto_Prueba,cv2.COLOR_BGR2RGB)

#localizar cara control A
lugar_Cara_A=fr.face_locations(foto_control)[0]
Cara_codoficada_A=fr.face_encodings(foto_control)[0]

#localizar cara control B
lugar_Cara_B=fr.face_locations(foto_Prueba)[0]
Cara_codoficada_B=fr.face_encodings(foto_Prueba)[0]

#mostrar rectangulo verde A
cv2.rectangle(foto_control,
             (lugar_Cara_A[3],lugar_Cara_A[0]),
             (lugar_Cara_A[1],lugar_Cara_A[2]),
             (0,255,0),2 )

#mostrar rectangulo verde B
cv2.rectangle(foto_Prueba,
             (lugar_Cara_B[3],lugar_Cara_B[0]),
             (lugar_Cara_B[1],lugar_Cara_B[2]),
             (0,255,0),2)

#realizar comparacion #pide una lista face_encoding por eso se coloca entre corchetes
resultado=fr.compare_faces([Cara_codoficada_A],Cara_codoficada_B)

#medida de la distancia #siempre formato lista []
distancia= fr.face_distance([Cara_codoficada_A],Cara_codoficada_B)

#mostrar resultado
cv2.putText(foto_Prueba,
            f"{resultado} , {distancia.round(2)}",
            (50,50),cv2.FONT_HERSHEY_COMPLEX,1,
            (0,255,0),2)

#mostrar img
cv2.imshow("foto control", foto_control)
cv2.imshow("foto prueba", foto_Prueba)
#mantener programa abierta
cv2.waitKey(0)