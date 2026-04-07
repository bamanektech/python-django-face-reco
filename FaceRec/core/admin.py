from django.contrib import admin
from .models import Person,Attendance

@admin.register(Person)
class PersonAdmin(admin.ModelAdmin):
    list_display = ('emp_id', 'name', 'image')

@admin.register(Attendance)
class AttendanceAdmin(admin.ModelAdmin):
    list_display = ('id', 'emp_id', 'timestamp')
