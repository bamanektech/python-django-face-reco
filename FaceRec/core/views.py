import logging
from django.http import JsonResponse
from django.views import View
from asgiref.sync import sync_to_async
import asyncio
import time
from rest_framework.parsers import MultiPartParser , FormParser
from rest_framework.exceptions import ValidationError
from django.views.decorators.csrf import csrf_exempt
from django.utils.decorators import method_decorator
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from django.conf import settings
from django.utils import timezone
from datetime import timedelta
import os
import numpy as np
import cv2
import mediapipe as mp
from PIL import Image
from deepface import DeepFace
from sklearn.metrics.pairwise import cosine_similarity
from .models import Person, Attendance
from .serializers import PersonSerializer, ImageUploadSerializer , PersonalFaceRecognitionSerializer
import tempfile
import gc
# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

@sync_to_async
def process_image(file_path):
    import gc
    logger.debug(f"Processing image at path: {file_path}")
    image = cv2.imread(file_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    try:
        with mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.7) as face_detection:
            detection_result = face_detection.process(image_rgb)

            if not detection_result.detections or len(detection_result.detections) != 1 or detection_result.detections[0].score[0] < 0.75:
                logger.debug("No valid face detected.")
                return None

            embedding = DeepFace.represent(img_path=file_path, model_name='Facenet512', enforce_detection=False)[0]['embedding']
            return embedding
    finally:
        # Clean up memory
        del image, image_rgb, detection_result
        gc.collect()

@sync_to_async
def save_person_to_db(person):
    logger.debug(f"Saving person to DB: {person}")
    person.save()
    return person

@sync_to_async
def get_existing_person(emp_id):
    logger.debug(f"Fetching existing person with emp_id: {emp_id}")
    return Person.objects.filter(emp_id=emp_id).first()

@sync_to_async
def create_person(emp_id, name, image):
    logger.debug(f"Creating person: emp_id={emp_id}, name={name}")
    return Person.objects.create(emp_id=emp_id, name=name, image=image)

@sync_to_async
def get_all_persons_with_embeddings():
    logger.debug("Fetching all persons with embeddings")
    return list(Person.objects.exclude(embedding=None))

@sync_to_async
def check_recent_attendance(person, threshold=5):
    current_time = timezone.now()
    time_limit = current_time - timedelta(minutes=threshold)
    logger.debug(f"Checking recent attendance for {person} since {time_limit}")
    return Attendance.objects.filter(emp_id=person, timestamp__gte=time_limit).exists()

@sync_to_async
def create_attendance_record(person):
    logger.debug(f"Creating attendance record for {person}")
    return Attendance.objects.create(emp_id=person)

@sync_to_async
def save_temp_image(uploaded_file):
    logger.debug(f"Saving temporary image file")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
        for chunk in uploaded_file.chunks():
            temp_file.write(chunk)
        logger.debug(f"Temporary image saved at {temp_file.name}")
        return temp_file.name

@sync_to_async
def get_person_by_emp_id(emp_id):
    logger.debug(f"Getting person by emp_id: {emp_id}")
    return Person.objects.get(emp_id=emp_id)

@sync_to_async
def serialize_person(person):
    logger.debug(f"Serializing person: {person}")
    return PersonSerializer(person).data

# View to register or update a person
@method_decorator(csrf_exempt, name='dispatch')
class PersonRegisterOrUpdateView(View):
    parser_classes = (MultiPartParser, FormParser)

    async def post(self, request, *args, **kwargs):
        content_type = request.content_type
        logger.debug(f"Content-Type: {content_type}")

        emp_id = name = image = temp_file_path = None  # initialize upfront

        try:
            if content_type.startswith('multipart/form-data'):
                data = request.POST
                files = request.FILES
                emp_id = data.get('emp_id')
                name = data.get('name')
                image = files.get('image')
            elif content_type == 'application/json':
                try:
                    body = await request.body
                    data = json.loads(body)
                    emp_id = data.get('emp_id')
                    name = data.get('name')
                    image = None
                except Exception:
                    return JsonResponse({'error': 'Invalid JSON'}, status=400)
            else:
                return JsonResponse({'error': 'Unsupported content type'}, status=415)

            if not emp_id or not name or (content_type.startswith('multipart') and not image):
                return JsonResponse({'error': 'Missing required fields'}, status=400)

            existing_person = await get_existing_person(emp_id)

            if image:
                new_image_name = f"{emp_id}_{timestamp}.jpg"
                image.name = new_image_name

                temp_file_path = await save_temp_image(image)
                embedding = await process_image(temp_file_path)

                if not embedding:
                    return JsonResponse({'error': 'No valid face detected in the uploaded image.'}, status=400)

                if existing_person:
                    # Delete old image file if it exists and is not the default
                    old_image_path = existing_person.image.path if existing_person.image else None
                    existing_person.image = image
                    existing_person.embedding = embedding
                    await save_person_to_db(existing_person)
                    # Remove old image file after saving new one
                    if old_image_path and os.path.exists(old_image_path):
                        try:
                            os.remove(old_image_path)
                            logger.debug(f"Old image file {old_image_path} removed")
                        except Exception as e:
                            logger.warning(f"Failed to remove old image file: {e}")
                    serialized = await serialize_person(existing_person)
                    return JsonResponse({'data': serialized, 'message': 'Person updated successfully.'}, status=200)

                else:
                    person = await create_person(emp_id, name, image)
                    person.embedding = embedding
                    await save_person_to_db(person)
                    serialized = await serialize_person(person)
                    return JsonResponse({'data': serialized, 'message': 'Person created successfully.'}, status=201)

            else:
                return JsonResponse({'error': 'Image is required for registration/update.'}, status=400)

        except Exception as e:
            logger.exception("Unexpected error in person registration/update")
            return JsonResponse({'error': f'Internal Server Error: {str(e)}'}, status=500)

        finally:
            # Clean up temp file and memory
            if temp_file_path and os.path.exists(temp_file_path):
                os.remove(temp_file_path)
                logger.debug(f"Temp file {temp_file_path} removed")

            # Manually delete large objects if they exist
            for var in ['image', 'embedding']:
                if var in locals():
                    del locals()[var]

            gc.collect()


# View to delete a person
@method_decorator(csrf_exempt, name='dispatch')
class DeletePerson(View):
    async def post(self, request):
        logger.debug("DeletePerson POST called")
        emp_id = request.POST.get("emp_id")
        logger.debug(f"emp_id: {emp_id}")

        if not emp_id:
            logger.debug("emp_id is required but missing")
            return JsonResponse({"error": "emp_id is required"}, status=400)

        person = None  # Initialize person variable
        try:
            person = await sync_to_async(Person.objects.get)(emp_id=emp_id)
            logger.debug(f"Deleting person: {person}")
            image_path = person.image.path if person.image else None
            if image_path and os.path.exists(image_path):
                os.remove(image_path)
                logger.debug(f"Image file {image_path} removed")
            await sync_to_async(person.delete)()
            logger.debug("Person deleted successfully")

            return JsonResponse({"message": "Person deleted successfully"}, status=200)
        
        except Person.DoesNotExist:
            logger.debug("Person not found")
            return JsonResponse({"error": "Person not found"}, status=404)
        
        except Exception as e:
            logger.exception("Exception in DeletePerson")
            return JsonResponse({"error": str(e)}, status=500)
        
        finally:
            # Clean up large objects and memory manually
            if person:
                del person  # Release the person object from memory
            gc.collect()  # Trigger garbage collection

# FaceRecognitionView with memory cleanup
@method_decorator(csrf_exempt, name='dispatch')
class FaceRecognitionView(View):
    async def post(self, request):
        logger.debug("FaceRecognitionView POST called")
        data = request.POST.dict()
        files = request.FILES
        logger.debug(f"POST data: {data}, FILES: {files}")

        serializer = ImageUploadSerializer(data={**data, "image": files.get("image")})
        if not serializer.is_valid():
            logger.debug(f"Serializer errors: {serializer.errors}")
            return JsonResponse(serializer.errors, status=400)

        image = serializer.validated_data['image']
        temp_path = await save_temp_image(image)
        logger.debug(f"Temp image path: {temp_path}")

        try:
            uploaded_embedding = await process_image(temp_path)
            logger.debug(f"Uploaded embedding: {uploaded_embedding}")

            if not uploaded_embedding:
                logger.debug("Face not detected in uploaded image")
                return JsonResponse({"success": False, "message": "Face not detected."}, status=400)

            persons = await get_all_persons_with_embeddings()
            logger.debug(f"Persons with embeddings: {persons}")
            best_match = None
            best_similarity = -1

            for person in persons:
                similarity = cosine_similarity([uploaded_embedding], [person.embedding])[0][0]
                logger.debug(f"Comparing with {person.emp_id}: similarity={similarity}")
                if similarity > best_similarity:
                    best_match = person
                    best_similarity = similarity

            MATCH_THRESHOLD = 0.75
            logger.debug(f"Best match: {best_match}, similarity: {best_similarity}")
            if best_match and best_similarity > MATCH_THRESHOLD:
                if await check_recent_attendance(best_match):
                    logger.debug("Recent attendance found")
                    return JsonResponse({
                        "success": True,
                        "emp_id": best_match.emp_id,
                        "name": best_match.name,
                        "photo": request.build_absolute_uri(best_match.image.url),
                        "similarity": best_similarity,
                        "time": timezone.localtime(timezone.now()).strftime("%Y-%m-%d %H:%M:%S")
                    })

                await create_attendance_record(best_match)
                logger.debug("Attendance record created")
                return JsonResponse({
                    "success": True,
                    "emp_id": best_match.emp_id,
                    "name": best_match.name,
                    "photo": request.build_absolute_uri(best_match.image.url),
                    "similarity": best_similarity,
                    "time": timezone.localtime(timezone.now()).strftime("%Y-%m-%d %H:%M:%S")
                })

            logger.debug("No match found")
            return JsonResponse({"success": False, "message": "No match found"}, status=200)
        except Exception as e:
            logger.exception("Exception in FaceRecognitionView")
            return JsonResponse({"error": str(e)}, status=500)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
                logger.debug(f"Temp file {temp_path} removed")
            gc.collect()  # Ensure garbage collection occurs

# PersonalFaceRecognition with memory cleanup
@method_decorator(csrf_exempt, name='dispatch')
class PersonalFaceRecognition(View):
    async def post(self, request):
        logger.debug("PersonalFaceRecognition POST called")
        data = request.POST.dict()
        files = request.FILES
        logger.debug(f"POST data: {data}, FILES: {files}")

        serializer = PersonalFaceRecognitionSerializer(data={**data, "image": files.get("image")})
        if not serializer.is_valid():
            logger.debug(f"Serializer errors: {serializer.errors}")
            return JsonResponse(serializer.errors, status=400)

        emp_id = serializer.validated_data['emp_id']
        image = serializer.validated_data['image']
        temp_path = await save_temp_image(image)
        logger.debug(f"Temp image path: {temp_path}")

        try:
            try:
                person = await get_person_by_emp_id(emp_id)
                logger.debug(f"Person found: {person}")
            except Person.DoesNotExist:
                logger.debug("Person not found")
                return JsonResponse({"error": "Person not found."}, status=404)

            uploaded_embedding = await process_image(temp_path)
            logger.debug(f"Uploaded embedding: {uploaded_embedding}")
            if not uploaded_embedding:
                logger.debug("Face not detected in uploaded image")
                return JsonResponse({"success": False, "message": "Face not detected."}, status=400)

            similarity = cosine_similarity([uploaded_embedding], [person.embedding])[0][0]
            logger.debug(f"Similarity: {similarity}")
            MATCH_THRESHOLD = 0.75
            if similarity > MATCH_THRESHOLD:
                if await check_recent_attendance(person):
                    logger.debug("Recent attendance found")
                    return JsonResponse({
                        "success": True,
                        "message": "Same person detected recently.",
                        "emp_id": person.emp_id,
                        "name": person.name,
                        "photo": request.build_absolute_uri(person.image.url),
                        "similarity": similarity,
                        "time": timezone.localtime(timezone.now()).strftime("%Y-%m-%d %H:%M:%S")
                    })

                await create_attendance_record(person)
                logger.debug("Attendance record created")
                return JsonResponse({
                    "success": True,
                    "emp_id": person.emp_id,
                    "name": person.name,
                    "photo": request.build_absolute_uri(person.image.url),
                    "similarity": similarity,
                    "time": timezone.localtime(timezone.now()).strftime("%Y-%m-%d %H:%M:%S")
                })

            logger.debug("No match found")
            return JsonResponse({"success": False, "message": "No match found"}, status=200)

        except Exception as e:
            logger.exception("Exception in PersonalFaceRecognition")
            return JsonResponse({"error": str(e)}, status=500)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
                logger.debug(f"Temp file {temp_path} removed")
            gc.collect()  # Ensure garbage collection occurs
# A simple test view
class TestView(View):
    async def get(self, request):
        logger.debug("TestView GET called")
        return JsonResponse({"message": "Server is Running!"})