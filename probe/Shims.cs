using System;

namespace JetBrains.Annotations
{
    [AttributeUsage(AttributeTargets.All)]
    internal sealed class NotNullAttribute : Attribute { }

    [AttributeUsage(AttributeTargets.All)]
    internal sealed class CanBeNullAttribute : Attribute { }

    [AttributeUsage(AttributeTargets.All)]
    internal sealed class PublicAPIAttribute : Attribute { }

    [AttributeUsage(AttributeTargets.All)]
    internal sealed class ItemNotNullAttribute : Attribute { }

    [AttributeUsage(AttributeTargets.All)]
    internal sealed class ItemCanBeNullAttribute : Attribute { }

    [AttributeUsage(AttributeTargets.All)]
    internal sealed class UsedImplicitlyAttribute : Attribute { }
}

namespace Newtonsoft.Json
{
    [AttributeUsage(AttributeTargets.Property | AttributeTargets.Field | AttributeTargets.Parameter)]
    internal sealed class JsonPropertyAttribute : Attribute
    {
        public string PropertyName { get; set; }
        public NullValueHandling NullValueHandling { get; set; }
        public JsonPropertyAttribute() { }
        public JsonPropertyAttribute(string propertyName) { PropertyName = propertyName; }
    }

    [AttributeUsage(AttributeTargets.Property | AttributeTargets.Field | AttributeTargets.Parameter)]
    internal sealed class JsonIgnoreAttribute : Attribute { }

    internal enum NullValueHandling
    {
        Include = 0,
        Ignore = 1,
    }
}

namespace HackF5.UnitySpy.Crawler
{
    internal static class CrawlerNamespacePlaceholder { }
}

namespace System.Runtime.InteropServices.WindowsRuntime
{
    internal static class WindowsRuntimePlaceholder { }
}
