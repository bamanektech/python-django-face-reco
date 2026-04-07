from rest_framework import serializers
from .models import Person

class PersonSerializer(serializers.ModelSerializer):
    class Meta:
        model = Person
        fields = ['emp_id', 'name', 'image']


class ImageUploadSerializer(serializers.Serializer):
    image = serializers.ImageField(required=True)

    def validate_image(self, value):
        # Check if image size exceeds 5MB
        if value.size > 5 * 1024 * 1024:  # 5MB
            raise serializers.ValidationError("Image size should not exceed 5MB.")
        return value


class PersonalFaceRecognitionSerializer(serializers.Serializer):
    emp_id = serializers.CharField(required=True, max_length=255)
    image = serializers.ImageField(required=True)
    def validate_image(self, value):
        # Check if image size exceeds 5MB
        if value.size > 5 * 1024 * 1024:  # 5MB
            raise serializers.ValidationError("Image size should not exceed 5MB.")
        return value