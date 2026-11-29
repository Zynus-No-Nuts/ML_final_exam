from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('submit', views.WineQualityAPIView.as_view(), name='submit_api'),
    path('predict-form', views.submit_form, name='submit_form'),
]
