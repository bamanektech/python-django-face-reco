from django.db import models

class Person(models.Model):
    emp_id = models.IntegerField(primary_key=True, null=False, unique=True, editable=False, default=0)
    name = models.CharField(max_length=255)
    image = models.ImageField(upload_to='images/')
    embedding = models.JSONField(null=True, blank=True)

    def __str__(self):
        return self.name


class Attendance(models.Model):  
    id = models.AutoField(primary_key=True, editable=False) 
    emp_id = models.ForeignKey(Person, on_delete=models.CASCADE, related_name='attendances')  
    timestamp = models.DateTimeField(auto_now_add=True) 

    def __str__(self):
        return f"{self.emp_id.name} - {self.timestamp}"
