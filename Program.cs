using Microsoft.ML;
using Microsoft.ML.Data;
using TaxiFarePrediction;


Console.OutputEncoding = System.Text.Encoding.UTF8;

string _trainDataPath = Path.Combine(Environment.CurrentDirectory, "Data", "taxi-fare-train.csv");
string _testDataPath  = Path.Combine(Environment.CurrentDirectory, "Data", "taxi-fare-test.csv");
string _modelPath     = Path.Combine(Environment.CurrentDirectory, "Data", "Model.zip");

PrintHeader();
CheckDataFiles(_trainDataPath, _testDataPath);

Console.WriteLine("\n[1/4] Ініціалізація середовища ML.NET...");
MLContext mlContext = new MLContext(seed: 0);
Console.WriteLine("      Контекст ML.NET успішно створено.\n");

Console.WriteLine("[2/4] Навчання моделі...");
var model = Train(mlContext, _trainDataPath);
Console.WriteLine("      Модель успішно навчено.\n");

SaveModel(mlContext, model, _trainDataPath, _modelPath);

Console.WriteLine("[3/4] Оцінка якості моделі на тестових даних...");
Evaluate(mlContext, model);

Console.WriteLine("[4/4] Прогнозування вартості для тестового прикладу...");
TestSinglePrediction(mlContext, model);

Console.WriteLine("\nНатисніть будь-яку клавішу для виходу...");
Console.ReadKey();

ITransformer Train(MLContext mlContext, string dataPath)
{
    IDataView dataView = mlContext.Data.LoadFromTextFile<TaxiTrip>(
        dataPath,
        hasHeader: true,
        separatorChar: ',');

    Console.WriteLine("      Дані успішно завантажено з файлу.");

    var pipeline = mlContext.Transforms
        .CopyColumns(outputColumnName: "Label", inputColumnName: "FareAmount")

        // One-Hot кодування категоріальних ознак
        .Append(mlContext.Transforms.Categorical.OneHotEncoding(
            outputColumnName: "VendorIdEncoded",   inputColumnName: "VendorId"))
        .Append(mlContext.Transforms.Categorical.OneHotEncoding(
            outputColumnName: "RateCodeEncoded",   inputColumnName: "RateCode"))
        .Append(mlContext.Transforms.Categorical.OneHotEncoding(
            outputColumnName: "PaymentTypeEncoded", inputColumnName: "PaymentType"))

        .Append(mlContext.Transforms.Concatenate("Features",
            "VendorIdEncoded",
            "RateCodeEncoded",
            "PassengerCount",
            "TripDistance",
            "PaymentTypeEncoded"))

        .Append(mlContext.Regression.Trainers.FastTree());

    Console.WriteLine("      Конвеєр трансформацій побудовано.");
    Console.WriteLine("      Запуск навчання (FastTree Regression)...");

    var model = pipeline.Fit(dataView);
    return model;
}

void Evaluate(MLContext mlContext, ITransformer model)
{
    IDataView dataView = mlContext.Data.LoadFromTextFile<TaxiTrip>(
        _testDataPath,
        hasHeader: true,
        separatorChar: ',');

    var predictions = model.Transform(dataView);
    var metrics = mlContext.Regression.Evaluate(predictions, "Label", "Score");

    Console.WriteLine();
    Console.WriteLine("╔══════════════════════════════════════════════════╗");
    Console.WriteLine("║       Метрики якості регресійної моделі          ║");
    Console.WriteLine("╠══════════════════════════════════════════════════╣");
    Console.WriteLine($"║  R² (коефіцієнт детермінації): {metrics.RSquared,14:0.####}   ║");
    Console.WriteLine($"║  RMSE (середньокв. відхилення): {metrics.RootMeanSquaredError,13:0.####}   ║");
    Console.WriteLine($"║  MAE  (середнє абс. відхилення): {metrics.MeanAbsoluteError,12:0.####}   ║");
    Console.WriteLine($"║  Loss (середня абс. втрата):     {metrics.MeanSquaredError,12:0.####}   ║");
    Console.WriteLine("╠══════════════════════════════════════════════════╣");

    string rSquaredComment = metrics.RSquared switch
    {
        >= 0.9  => "Відмінно! Модель дуже добре пояснює дані.",
        >= 0.75 => "Добре. Модель достатньо точна.",
        >= 0.5  => "Задовільно. Є можливості для покращення.",
        _       => "Погано. Модель потребує доопрацювання."
    };
    Console.WriteLine($"║  Висновок: {rSquaredComment,-39}║");
    Console.WriteLine("╚══════════════════════════════════════════════════╝");
    Console.WriteLine();
}

void TestSinglePrediction(MLContext mlContext, ITransformer model)
{
    var predictionFunction = mlContext.Model
        .CreatePredictionEngine<TaxiTrip, TaxiTripFarePrediction>(model);

    // Тестовий приклад із лабораторної роботи (фактична вартість: $15.5)
    var taxiTripSample = new TaxiTrip()
    {
        VendorId       = "VTS",
        RateCode       = "1",
        PassengerCount = 1,
        TripTime       = 1140,
        TripDistance   = 3.75f,
        PaymentType    = "CRD",
        FareAmount     = 0  // прогнозується
    };

    var prediction = predictionFunction.Predict(taxiTripSample);
    float actual   = 15.5f;
    float error    = Math.Abs(prediction.FareAmount - actual);
    float errorPct = error / actual * 100f;

    Console.WriteLine();
    Console.WriteLine("╔══════════════════════════════════════════════════╗");
    Console.WriteLine("║            Результат прогнозування               ║");
    Console.WriteLine("╠══════════════════════════════════════════════════╣");
    Console.WriteLine($"║  Перевізник:          {taxiTripSample.VendorId,-28}║");
    Console.WriteLine($"║  Тариф:               {taxiTripSample.RateCode,-28}║");
    Console.WriteLine($"║  Кількість пасажирів: {taxiTripSample.PassengerCount,-28}║");
    Console.WriteLine($"║  Відстань (милі):     {taxiTripSample.TripDistance,-28}║");
    Console.WriteLine($"║  Спосіб оплати:       {taxiTripSample.PaymentType,-28}║");
    Console.WriteLine("╠══════════════════════════════════════════════════╣");
    Console.WriteLine($"║  Прогнозована вартість: ${prediction.FareAmount,-26:0.00}║");
    Console.WriteLine($"║  Фактична вартість:     ${actual,-26:0.00}║");
    Console.WriteLine($"║  Похибка:               ${error,-19:0.00} ({errorPct:0.0}%)  ║");
    Console.WriteLine("╚══════════════════════════════════════════════════╝");
    Console.WriteLine();
}

void SaveModel(MLContext mlContext, ITransformer model, string dataPath, string modelPath)
{
    IDataView dataView = mlContext.Data.LoadFromTextFile<TaxiTrip>(
        dataPath, hasHeader: true, separatorChar: ',');

    mlContext.Model.Save(model, dataView.Schema, modelPath);
    Console.WriteLine($"      Модель збережено: {modelPath}\n");
}


void CheckDataFiles(string trainPath, string testPath)
{
    bool trainExists = File.Exists(trainPath);
    bool testExists  = File.Exists(testPath);

    Console.WriteLine($"\n  Файл навчання:  {(trainExists ? "✓" : "✗")} {trainPath}");
    Console.WriteLine($"  Файл тестування:{(testExists  ? "✓" : "✗")} {testPath}");

    if (!trainExists || !testExists)
    {
        Console.ForegroundColor = ConsoleColor.Red;
        Console.WriteLine("\n  ПОМИЛКА: Не знайдено файли даних!");
        Console.WriteLine("  Завантажте taxi-fare-train.csv та taxi-fare-test.csv");
        Console.WriteLine("  з репозиторію dotnet/machinelearning-samples і помістіть");
        Console.WriteLine($"  їх у папку: {Path.GetDirectoryName(trainPath)}");
        Console.ResetColor();
        Console.WriteLine("\nНатисніть будь-яку клавішу для виходу...");
        Console.ReadKey();
        Environment.Exit(1);
    }
}

void PrintHeader()
{
    Console.ForegroundColor = ConsoleColor.Cyan;
    Console.WriteLine("╔══════════════════════════════════════════════════╗");
    Console.WriteLine("║      Лабораторна робота №1 — ML.NET              ║");
    Console.WriteLine("║   Прогнозування вартості таксі (Регресія)        ║");
    Console.WriteLine("║      Набір даних: NYC TLC Taxi Trip              ║");
    Console.WriteLine("╚══════════════════════════════════════════════════╝");
    Console.ResetColor();
}
