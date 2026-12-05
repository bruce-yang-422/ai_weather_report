using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace WeatherReport;

internal sealed record Recipient(
    [property: JsonPropertyName("type")] string Type,
    [property: JsonPropertyName("id")] string Id,
    [property: JsonPropertyName("name")] string Name = "");

internal static class Recipients
{
    internal const string Key = "telegram_recipients";
    internal const string LegacyKey = "telegram_chat_ids";

    internal static IEnumerable<Recipient> Read(Dictionary<string, JsonElement> settings)
    {
        if (settings.TryGetValue(Key, out var list))
            return Parse(list);
        var legacy = settings.GetValueOrDefault(LegacyKey);
        if (legacy.ValueKind is not JsonValueKind.Array && string.IsNullOrWhiteSpace(legacy.Str()))
            legacy = JsonSerializer.SerializeToElement(Environment.GetEnvironmentVariable("TELEGRAM_CHAT_IDS") ?? "");
        return FromLegacy(legacy);
    }

    internal static Recipient[] Parse(JsonElement list)
    {
        if (list.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException("telegram_recipients 必須是清單。");
        return Normalize(list.Items().Select(item => new Recipient(
            item.Get("type").Str(), item.Get("id").Str(), item.Get("name").Str())));
    }

    internal static Recipient[] FromLegacy(JsonElement legacy)
    {
        var ids = legacy.ValueKind == JsonValueKind.Array
            ? legacy.Items().Select(item => item.Str())
            : legacy.Str().Split(',');
        return ids.Select(id => id.Trim()).Where(id => id.Length > 0)
            .Select(id => new Recipient(id.StartsWith('-') || id.StartsWith('@') ? "group" : "person", id))
            .DistinctBy(recipient => recipient.Id).ToArray();
    }

    internal static Recipient[] Normalize(IEnumerable<Recipient> rows)
    {
        var result = new List<Recipient>();
        var ids = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var row in rows)
        {
            string id = row.Id.Trim();
            string name = row.Name.Trim();
            if (row.Type == "group" && id.StartsWith('@') && id.Length > 1 &&
                id[1..].All(character => char.IsAsciiLetterOrDigit(character) || character == '_'))
            {
                if (!ids.Add(id)) throw new InvalidDataException($"收件人 {id} 重複。");
                result.Add(row with { Id = id, Name = name });
                continue;
            }
            if (!long.TryParse(id, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long number)
                || (row.Type == "person" ? number <= 0 : row.Type != "group" || number >= 0))
                throw new InvalidDataException($"收件人第 {result.Count + 1} 列：個人 ID 須為正整數，群組 ID 須為負整數。");
            id = number.ToString(CultureInfo.InvariantCulture);
            if (!ids.Add(id)) throw new InvalidDataException($"收件人 {id} 重複。");
            result.Add(row with { Id = id, Name = name });
        }
        return result.ToArray();
    }
}
