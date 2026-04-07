from django.urls import path
from . import views

urlpatterns = [
    path('person/', views.PersonRegisterOrUpdateView.as_view(), name='person-create'),
    path('test/', views.TestView.as_view(), name='test-view'),
    path('recognize-face/', views.FaceRecognitionView.as_view(), name='recognize-face'),
    path('delete/',views.DeletePerson.as_view(),name='delete-person'),
    path('recognize-personal/',views.PersonalFaceRecognition.as_view(),name='check-personal'),
]
