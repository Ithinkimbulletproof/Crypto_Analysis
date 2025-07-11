from django.db import models


class MarketData(models.Model):
    cryptocurrency = models.CharField(max_length=50)
    date = models.DateTimeField()
    open_price = models.FloatField()
    high_price = models.FloatField()
    low_price = models.FloatField()
    close_price = models.FloatField()
    volume = models.FloatField()

    class Meta:
        unique_together = ("cryptocurrency", "date")

    def __str__(self):
        return f"{self.cryptocurrency} | {self.date} | Close: {self.close_price:.2f}"


class IndicatorData(models.Model):
    cryptocurrency = models.CharField(max_length=50)
    date = models.DateTimeField()
    indicator_name = models.CharField(max_length=100)
    value = models.FloatField()

    class Meta:
        unique_together = ("cryptocurrency", "date", "indicator_name")
        indexes = [
            models.Index(fields=["cryptocurrency", "date"]),
            models.Index(fields=["cryptocurrency", "indicator_name"]),
            models.Index(fields=["date", "indicator_name"]),
        ]

    def __str__(self):
        return f"{self.cryptocurrency} - {self.indicator_name} - {self.date}"


class CryptoPrediction(models.Model):
    symbol = models.CharField(max_length=20)
    current_price = models.FloatField(null=True, blank=True)
    price_1h = models.FloatField(null=True, blank=True)
    price_24h = models.FloatField(null=True, blank=True)
    change_percent_1h = models.FloatField(null=True, blank=True)
    change_percent_24h = models.FloatField(null=True, blank=True)
    prediction_date = models.DateTimeField(auto_now_add=True)
    confidence = models.FloatField(default=0.9)

    def __str__(self):
        return f"{self.symbol} | {self.prediction_date}"
