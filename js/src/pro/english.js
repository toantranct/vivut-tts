// Made by js/tools/build_pro_text.py from textnorm_en.py. Change the rules there, not here.
import { r, sub, search, match, findall, has, get, sum, any, enumerate, split, rstrip, strip, lstrip, isascii, islower, isupper, isdigit, isalpha, count } from "../text/python.js";
import { _clean, partition, rpartition, range, divmod } from "./signs.js";

const _ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"];
const _TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
const _SCALES = [[1000000000000, "trillion"], [1000000000, "billion"], [1000000, "million"], [1000, "thousand"]];
const _IRREGULAR = { one: "first", two: "second", three: "third", five: "fifth", eight: "eighth", nine: "ninth", twelve: "twelfth" };
const _MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const _MONTH_OF = { Jan: "January", Feb: "February", Mar: "March", Apr: "April", May: "May", Jun: "June", Jul: "July", Aug: "August", Sep: "September", Oct: "October", Nov: "November", Dec: "December", January: "January", February: "February", March: "March", April: "April", June: "June", July: "July", August: "August", September: "September", October: "October", November: "November", December: "December", Sept: "September" };
const _SAID = new Set(["AIDS", "ASEAN", "CAPTCHA", "COVID", "FIFA", "FOMO", "GIF", "IELTS", "IKEA", "LAN", "LASER", "MERS", "NASA", "NASCAR", "NASDAQ", "NATO", "OPEC", "PIN", "RADAR", "RAM", "ROM", "SARS", "SAT", "SCUBA", "SEAL", "SIM", "SWAT", "SWOT", "TOEFL", "TOEIC", "UEFA", "UNESCO", "UNICEF", "WAN", "WIFI", "YOLO"]);
const _EMPHASIS = new Set(["A", "AFTER", "AGAIN", "ALERT", "ALL", "AM", "AN", "AND", "ANY", "ARE", "AS", "AT", "BE", "BEST", "BIG", "BUT", "BY", "CALL", "CAN", "CLOSE", "COME", "DAY", "DO", "DONE", "DOWN", "END", "ENTER", "EVER", "FOR", "FREE", "FROM", "GET", "GO", "GOOD", "GREAT", "HAS", "HAVE", "HE", "HELLO", "HELP", "HERE", "HOT", "HOW", "I", "IF", "IN", "IS", "IT", "JUST", "LOVE", "ME", "MORE", "MUST", "MY", "NEED", "NEVER", "NEW", "NO", "NOT", "NOW", "OF", "OFF", "ON", "ONE", "ONLY", "OPEN", "OR", "OUT", "OVER", "PLEASE", "SALE", "SAVE", "SO", "SORRY", "STOP", "THANK", "THAT", "THE", "THIS", "TODAY", "TWO", "UP", "VERY", "WAIT", "WANT", "WAS", "WAY", "WE", "WHAT", "WHEN", "WHO", "WHY", "WILL", "WITH", "WORLD", "YES", "YOU", "YOUR"]);
const _UNITS = { "km/h": ["kilometer per hour", "kilometers per hour"], "km/s": ["kilometer per second", "kilometers per second"], "m/s": ["meter per second", "meters per second"], mph: ["mile per hour", "miles per hour"], km2: ["square kilometer", "square kilometers"], m2: ["square meter", "square meters"], m3: ["cubic meter", "cubic meters"], km: ["kilometer", "kilometers"], cm: ["centimeter", "centimeters"], mm: ["millimeter", "millimeters"], m: ["meter", "meters"], kg: ["kilogram", "kilograms"], mg: ["milligram", "milligrams"], g: ["gram", "grams"], lbs: ["pound", "pounds"], lb: ["pound", "pounds"], oz: ["ounce", "ounces"], ft: ["foot", "feet"], ml: ["milliliter", "milliliters"], mL: ["milliliter", "milliliters"], L: ["liter", "liters"], "°C": ["degree Celsius", "degrees Celsius"], "°F": ["degree Fahrenheit", "degrees Fahrenheit"], "°": ["degree", "degrees"], "%": ["percent", "percent"], KB: ["kilobyte", "kilobytes"], MB: ["megabyte", "megabytes"], GB: ["gigabyte", "gigabytes"], TB: ["terabyte", "terabytes"], Mbps: ["megabit per second", "megabits per second"], Gbps: ["gigabit per second", "gigabits per second"], kbps: ["kilobit per second", "kilobits per second"], Hz: ["hertz", "hertz"], kHz: ["kilohertz", "kilohertz"], MHz: ["megahertz", "megahertz"], GHz: ["gigahertz", "gigahertz"], kW: ["kilowatt", "kilowatts"], kWh: ["kilowatt hour", "kilowatt hours"], mAh: ["milliamp hour", "milliamp hours"], ms: ["millisecond", "milliseconds"], secs: ["second", "seconds"], sec: ["second", "seconds"], s: ["second", "seconds"], mins: ["minute", "minutes"], min: ["minute", "minutes"], hrs: ["hour", "hours"], hr: ["hour", "hours"], h: ["hour", "hours"] };
const _DONG = ["Vietnamese dong", "Vietnamese dong", "", ""];
const _MONEY = { "$": ["dollar", "dollars", "cent", "cents"], USD: ["dollar", "dollars", "cent", "cents"], "£": ["pound", "pounds", "penny", "pence"], GBP: ["pound", "pounds", "penny", "pence"], "€": ["euro", "euros", "cent", "cents"], EUR: ["euro", "euros", "cent", "cents"], "₫": ["Vietnamese dong", "Vietnamese dong", "", ""], VND: ["Vietnamese dong", "Vietnamese dong", "", ""], "VNĐ": ["Vietnamese dong", "Vietnamese dong", "", ""], "¥": ["yen", "yen", "", ""] };
const _MAGNITUDE = { k: "thousand", K: "thousand", m: "million", M: "million", bn: "billion", B: "billion", thousand: "thousand", million: "million", billion: "billion", trillion: "trillion" };
const _COUNTED = new Set(["acres", "books", "bottles", "boxes", "calories", "cars", "cases", "children", "copies", "customers", "dollars", "downloads", "employees", "euros", "families", "feet", "files", "followers", "homes", "houses", "items", "jobs", "kilometers", "members", "men", "meters", "miles", "orders", "pages", "patients", "people", "person", "pieces", "points", "pounds", "products", "records", "residents", "rows", "seats", "shares", "soldiers", "steps", "students", "subscribers", "tickets", "times", "units", "users", "views", "votes", "women", "words", "workers", "yards"]);
const _YEAR_CUE = new Set(["after", "april", "around", "august", "autumn", "before", "by", "circa", "class", "december", "during", "early", "fall", "february", "from", "in", "january", "july", "june", "late", "march", "may", "mid", "november", "october", "of", "september", "since", "spring", "summer", "till", "until", "winter", "year"]);
const _PLAIN = { Mr: "Mister", Mrs: "Missus", Ms: "Miz", Dr: "Doctor", Prof: "Professor", Jr: "Junior", Sr: "Senior", Mt: "Mount", vs: "versus", Vs: "versus", etc: "et cetera", approx: "approximately", Approx: "Approximately", dept: "department", Dept: "Department", Inc: "Incorporated", Ltd: "Limited", Co: "Company", Corp: "Corporation", Ave: "Avenue", Blvd: "Boulevard", Rd: "Road", Gov: "Governor", Gen: "General", Sen: "Senator", max: "maximum", Max: "Maximum", est: "estimated", Est: "Established" };
const _DAYS = { Mon: "Monday", Tue: "Tuesday", Wed: "Wednesday", Thu: "Thursday", Fri: "Friday", Sat: "Saturday", Sun: "Sunday" };

function _cardinal(n) {
  if (n < 20) {
    return _ONES[n];
  }
  if (n < 100) {
    return _TENS[Math.floor(n / 10)] + (n % 10 ? ` ${_ONES[n % 10]}` : "");
  }
  if (n < 1000) {
    return `${_ONES[Math.floor(n / 100)]} hundred` + (n % 100 ? ` ${_cardinal(n % 100)}` : "");
  }
  for (let [size, name] of _SCALES) {
    if (n >= size) {
      return `${_cardinal(Math.floor(n / size))} ${name}` + (n % size ? ` ${_cardinal(n % size)}` : "");
    }
  }
  return "";
}

function _digits(s) {
  s = sub(r("\\D"), "", s);
  let size = s.length % 4 ? 3 : 4;
  let groups = s.length > 4 ? [...range(0, s.length, size)].map((i) => s.slice(i, i + size)) : [s];
  if (groups.length > 1 && groups.at(-1).length === 1) {
    groups.splice(-2, Infinity, groups.at(-2) + groups.at(-1));
  }
  return [...[...groups].map((g) => [...[...g].map((d) => _ONES[parseInt(d, 10)])].join(" "))].join(", ");
}

function _number(s) {
  let words;
  let [whole, dot, frac] = partition(s, ".");
  let plain = whole.replaceAll(",", "");
  if (plain.length > 15 || (plain.length > 1 && plain[0] === "0")) {
    words = _digits(plain);
  } else if (!has(whole, ",") && !dot && plain.length > 7 && !plain.endsWith("000")) {
    words = _digits(plain);
  } else {
    words = _cardinal(parseInt(plain || 0, 10));
  }
  if (frac) {
    words += " point " + [...[...frac].map((d) => _ONES[parseInt(d, 10)])].join(" ");
  }
  return words;
}

function _ordinal(n) {
  let [head, _, last] = rpartition(_cardinal(n), " ");
  if (has(_IRREGULAR, last)) {
    last = _IRREGULAR[last];
  } else if (last.endsWith("y")) {
    last = last.slice(0, -1) + "ieth";
  } else {
    last += "th";
  }
  return strip(`${head} ${last}`);
}

function _paired(s) {
  if (s.length > 4) {
    return _digits(s);
  }
  if (s.length < 3 || s[0] === "0" || s.endsWith("00")) {
    return _number(s);
  }
  let [head, tail] = [parseInt(s.slice(0, -2), 10), parseInt(s.slice(-2), 10)];
  return `${_cardinal(head)} ${tail < 10 ? "oh " : ""}${_cardinal(tail)}`;
}

function _year(n) {
  if (2000 <= n && n < 2010 || (n % 1000) === 0) {
    return _cardinal(n);
  }
  let [head, tail] = divmod(n, 100);
  if (!tail) {
    return `${_cardinal(head)} hundred`;
  }
  return `${_cardinal(head)} ${tail < 10 ? "oh " : ""}${_cardinal(tail)}`;
}

function _plural(words) {
  if (words.endsWith("y")) {
    return words.slice(0, -1) + "ies";
  }
  return words + (words.endsWith("x") ? "es" : "s");
}

function _spell(s) {
  return [...s.toUpperCase()].join(" ");
}

function _sentence_end(m) {
  let rest = lstrip(m.input.slice((m.index + m[0].length), (m.index + m[0].length) + 3), " \"'”)");
  return m[0].endsWith(".") && (!rest || isupper(rest[0])) ? "." : "";
}

function _address(s) {
  let short;
  let names = ({ ".": "dot", "@": "at", "/": "slash", "-": "dash", _: "underscore", "+": "plus", "#": "hash", "=": "equals", "&": "and", "?": "question mark", "%": "percent", "~": "tilde" });
  let out = [];
  for (let part of findall(r("(?:(?![\\d_])[])+|\\d+|."), s)) {
    if (isdigit(part)) {
      out.push(_number(part));
    } else if (isalpha(part)) {
      short = has(new Set(["www", "vn", "uk", "io", "ai", "pdf", "csv", "html", "txt", "js"]), part.toLowerCase());
      out.push(short || part.length === 1 ? _spell(part) : part);
    } else {
      out.push(get(names, part, ""));
    }
  }
  return [...[...out].filter((p) => p)].join(" ");
}

function _addresses(text) {
  function speak(m) {
    let s = rstrip(m[0], ".,?!:;");
    return _address(sub(r("^https?:\\/\\/|\\/$"), "", s)) + m[0].slice(s.length);
  }
  text = sub(r("(?<![.+\\-])[.+\\-]+@[\\-]+(?:\\.[\\-]+)+"), speak, text);
  text = sub(r("(?<![])(?:https?:\\/\\/|www\\.)[^\\s\"”<>()]+"), speak, text);
  text = sub(r("(?<![.\\-])(?:[A-Za-z0-9\\-]+\\.)+(?:com|org|net|edu|gov|vn|io|ai|co|uk|us|info|app|dev|me|biz)(?![\\-])(?:\\/[./?=&%#\\-]*)?"), speak, text);
  text = sub(r("(?<![.\\-])[\\-]+\\.(?:pdf|docx?|xlsx?|pptx?|txt|csv|jpe?g|png|gif|mp3|mp4|zip|html?|json|py|js|exe|apk)(?![\\-])"), speak, text);
  function tag(m) {
    let words = sub(r("(?<=[a-z])(?=[A-Z])|(?<=(?![\\d_])[])(?=\\d)|_"), " ", m[1]);
    return `hashtag ${words}`;
  }
  text = sub(r("(?<![&])#(?=\\d*(?![\\d])[])([]+)"), tag, text);
  text = sub(r("#\\s?(?=\\d)"), " number ", text);
  return sub(r("(?<![.])@(?=[])"), " at ", text);
}

function _abbreviations(text) {
  text = sub(r("(?<![.])e\\.\\s?g\\.", "gi"), "for example", text);
  text = sub(r("(?<![.])i\\.\\s?e\\.", "gi"), "that is", text);
  text = sub(r("(?<![.])([ap])\\.\\s?m(?:\\.|(?![]))", "gi"), (m) => `${m[1].toUpperCase()} M${_sentence_end(m)}`, text);
  text = sub(r("(?<![])Ph\\.?\\s?D(?:\\.|(?![]))"), (m) => "P H D" + _sentence_end(m), text);
  text = sub(r("(?<![.])(?:[A-Z]\\.){2,}(?![])"), (m) => _spell(m[0].replaceAll(".", "")) + _sentence_end(m), text);
  text = sub(r("(?<![.])p\\.a\\."), (m) => "per annum" + _sentence_end(m), text);
  text = sub(r("(?<![])w\\/o(?![])"), "without", text);
  text = sub(r("(?<![])w\\/(?=[\\s])"), "with ", text);
  text = sub(r("(?<![])[Nn]o\\.\\s?(?=\\d)"), "number ", text);
  function saint_or_street(m) {
    let before = split(m.input.slice(Math.max(0, m.index - 30), m.index));
    let after = lstrip(m.input.slice((m.index + m[0].length)));
    let street = before.length && ((isupper(before.at(-1)[0]) && isalpha(before.at(-1).at(-1)) && !has(["In", "At", "The", "Visit", "Near", "To", "On"], before.at(-1))) || search(r("\\d(?:st|nd|rd|th)$"), before.at(-1)));
    if (isupper(after.slice(0, 1)) && !street) {
      return "Saint";
    }
    return "Street" + _sentence_end(m);
  }
  text = sub(r("(?<![])St(?![])\\.?"), saint_or_street, text);
  text = sub(r("(?<![\\d ])( ?)(?<![])([Mm])in\\."), (m) => `${m[1]}${m[2]}inimum`, text);
  function plain(m) {
    let word = _PLAIN[m[1]];
    let titles = new Set(["Mister", "Missus", "Miz", "Doctor", "Professor", "Mount", "versus", "Governor", "General", "Senator", "approximately", "Approximately"]);
    let joined = match(r(" (?:Ltd|Inc)(?![])"), m.input.slice((m.index + m[0].length), (m.index + m[0].length) + 5));
    return word + (has(titles, word) || joined ? "" : _sentence_end(m));
  }
  text = sub(r("(?<![.])(Mr|Mrs|Ms|Dr|Prof|Jr|Sr|Mt|vs|Vs|etc|approx|Approx|dept|Dept|Inc|Ltd|Co|Corp|Ave|Blvd|Rd|Gov|Gen|Sen|max|Max|est|Est)\\."), plain, text);
  text = sub(r("(?<![.])(Mr|Mrs|Ms|Dr|Prof)(?= [A-Z])"), (m) => _PLAIN[m[1]], text);
  text = sub(r("(?<![.])(vs|etc|approx)(?![.])"), (m) => _PLAIN[m[1]], text);
  return sub(r("(?<![])(?:(September|February|November|December|January|October|August|March|April|June|July|Sept|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\\.(?=\\s?\\d)|(Jan|Feb|Aug|Sept|Sep|Oct|Nov|Dec)\\.)"), (m) => _MONTH_OF[m[1] || m[2]] + (m[1] ? "" : _sentence_end(m)), text);
}

function _day(s) {
  return _ordinal(parseInt(s, 10));
}

function _dates(text) {
  function numeric(y, mon, d) {
    return `${_MONTHS[mon - 1]} ${_day(d)}, ${_year(parseInt(y, 10))}`;
  }
  text = sub(r("(?<![\\d/.\\-])(\\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\\d|3[01])(?![\\d/\\-])"), (m) => numeric(m[1], parseInt(m[2], 10), m[3]), text);
  text = sub(r("(?<![\\d/.\\-])(0?[1-9]|1[0-2])([/.\\-])(0?[1-9]|[12]\\d|3[01])(?:\\2)(\\d{4})(?![\\d/\\-])"), (m) => numeric(m[4], parseInt(m[1], 10), m[3]), text);
  text = sub(r("(?<![\\d/.\\-])(1[3-9]|2\\d|3[01])\\/(0?[1-9]|1[0-2])\\/(\\d{4})(?![\\d/\\-])"), (m) => numeric(m[3], parseInt(m[2], 10), m[1]), text);
  function month_day(m) {
    let out = `${_MONTH_OF[m[1]]} ${_day(m[2])}`;
    if (m[3]) {
      out += ` to ${_day(m[3])}`;
    }
    if (m[4]) {
      out += `, ${_year(parseInt(m[4], 10))}`;
    }
    return out;
  }
  text = sub(r("(?<![])(September|February|November|December|January|October|August|March|April|June|July|Sept|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) (0?[1-9]|[12]\\d|3[01])(?:st|nd|rd|th)?(?![/]|[.,:]\\d)(?:\\s?[–\\-]\\s?(0?[1-9]|[12]\\d|3[01])(?:st|nd|rd|th)?(?![/]|[.,:]\\d))?(?:,? (1[1-9]\\d\\d|20\\d\\d)(?![]|[.,]\\d))?"), month_day, text);
  function day_month(m) {
    let the = m.input.slice(Math.max(0, m.index - 4), m.index).toLowerCase() === "the " ? "" : "the ";
    let out = `${the}${_day(m[1])} of ${_MONTH_OF[m[2]]}`;
    return out + (m[3] ? `, ${_year(parseInt(m[3], 10))}` : "");
  }
  text = sub(r("(?<![.,:$/\\-])(0?[1-9]|[12]\\d|3[01])(?:st|nd|rd|th)?(?![/]|[.,:]\\d) (?:of )?(September|February|November|December|January|October|August|March|April|June|July|Sept|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)(?![a-z])(?:,? (1[1-9]\\d\\d|20\\d\\d)(?![]|[.,]\\d))?"), day_month, text);
  return sub(r("(?<![])(September|February|November|December|January|October|August|March|April|June|July|Sept|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec),? (1[1-9]\\d\\d|20\\d\\d)(?![]|[.,]\\d)"), (m) => `${_MONTH_OF[m[1]]} ${_year(parseInt(m[2], 10))}`, text);
}

function _weekdays(text) {
  return sub(r("(?<![])(Mon|Tue|Wed|Thu|Fri|Sat|Sun)(?![])\\.?\\s?[–\\-]\\s?(Mon|Tue|Wed|Thu|Fri|Sat|Sun)(?![])\\.?"), (m) => `${_DAYS[m[1]]} to ${_DAYS[m[2]]}`, text);
}

function _times(text) {
  function clock(m) {
    let [hour, minute, second, ap] = [parseInt(m[1], 10), parseInt(m[2], 10), m[3], m[4]];
    let words = _cardinal(hour);
    if (minute) {
      words += (minute < 10 ? " oh " : " ") + _cardinal(minute);
    } else if (!ap && !second) {
      words += hour > 12 || hour === 0 ? " hundred" : " o'clock";
    }
    if (second) {
      words += ` and ${_cardinal(parseInt(second, 10))} seconds`;
    }
    if (ap) {
      words += ` ${ap.toUpperCase()} M` + (m[0].endsWith(".") && _sentence_end(m) ? "." : "");
    }
    return words;
  }
  text = sub(r("(?<![\\d:.])([01]?\\d|2[0-4]):([0-5]\\d)(?::([0-5]\\d))?(?![\\d:])(?:\\s?([AaPp])(?:\\.\\s?[Mm]\\.|[Mm](?![])| M(?!['])))?"), clock, text);
  function hour_only(m) {
    return `${_cardinal(parseInt(m[1], 10))} ${m[2].toUpperCase()} M` + (m[0].endsWith(".") && _sentence_end(m) ? "." : "");
  }
  text = sub(r("(?<![\\d:.,])(1[0-2]|0?[1-9])\\s?([AaPp])(?:\\.\\s?[Mm]\\.|[Mm](?![])| M(?![']))"), hour_only, text);
  return sub(r("(?<![\\d:.])(\\d{1,3}):(\\d)(?![\\d:])"), (m) => `${_number(m[1])} to ${_number(m[2])}`, text);
}

function _phones(text) {
  function speak(m) {
    let s = m[0];
    if (match(r("(?:1[5-9]|20)\\d\\d-(?:1[5-9]|20)\\d\\d$"), s)) {
      return s;
    }
    let groups = findall(r("\\d+"), s);
    let total = sum([...groups].map((x) => x.length));
    let marked = has("+(0", s[0]);
    let dashed = has(s, "-") || (count(s, ".") >= 2 && groups.at(-1).length >= 3);
    let short = groups.length === 2 && groups[0].length === 3 && groups[1].length === 4 && has(s, "-");
    if (!(short || (total >= 8 && groups.length >= 2 && (marked || dashed)))) {
      return s;
    }
    let words = [...[...groups].map((g) => [...[...g].map((d) => _ONES[parseInt(d, 10)])].join(" "))].join(", ");
    return (s[0] === "+" ? "plus " : "") + words;
  }
  return sub(r("(?<![$£€.,])(?:\\+\\d{1,3}[ .\\-]?)?(?:\\(\\d{1,4}\\) ?|(?<![\\d\\-])\\d)\\d*(?:[ .\\-]\\d+)*(?![%])"), speak, text);
}

function _amount(number, magnitude, unit, attributive) {
  let cents, parts;
  let [one, many, small, smalls] = unit;
  magnitude = get(_MAGNITUDE, strip(magnitude), "");
  let [whole, dot, frac] = partition(number, ".");
  if (magnitude) {
    return `${_number(number)} ${magnitude} ${many}`;
  }
  if (small && frac.length === 2) {
    cents = parseInt(frac, 10);
    parts = [];
    if (parseInt(whole.replaceAll(",", ""), 10) || !cents) {
      parts.push(`${_number(whole)} ${whole === "1" ? one : many}`);
    }
    if (cents) {
      parts.push(`${_cardinal(cents)} ${cents === 1 ? small : smalls}`);
    }
    return [...parts].join(" and ");
  }
  return `${_number(number)} ${number === "1" || attributive ? one : many}`;
}

function _dong(text) {
  text = sub(r("(?<![.,])\\d{1,3}(?:\\.\\d{3})+(?=\\s?(?:₫|(?:đ|VNĐ|VND)(?!(?![_])[])))"), (m) => m[0].replaceAll(".", ","), text);
  return sub(r("((?:₫|(?<![])VN[ĐD])\\s?)(\\d{1,3}(?:\\.\\d{3})+)(?![]|[.,]\\d)"), (m) => m[1] + m[2].replaceAll(".", ","), text);
}

function _money(text) {
  function symbol(m) {
    let before = split(m.input.slice(Math.max(0, m.index - 3), m.index).toLowerCase());
    let attributive = Boolean(before.length && has(["a", "an"], before.at(-1)) && match(r("[ \\-](?:bill|note|coin|fee|ticket|gift)(?![])"), m.input.slice((m.index + m[0].length), (m.index + m[0].length) + 8)));
    return _amount(m[2], m[3], _MONEY[m[1]], attributive);
  }
  function code(m) {
    return _amount(m[1], m[2], _MONEY[m[3]], false);
  }
  text = sub(r("([$£€])(\\d{1,3}(?:,\\d{3})+(?:\\.\\d+)?|\\d+(?:\\.\\d+)?)((?:\\s?(?:thousand|million|billion|trillion)(?![])|(?:bn|[kKmMB])(?!(?![_])[]))?)\\s?[–\\-]\\s?[$£€]?(?=\\d)"), "$1$2$3 to $1", text);
  text = sub(r("([$£€₫¥])\\s?(\\d{1,3}(?:,\\d{3})+(?:\\.\\d+)?|\\d+(?:\\.\\d+)?)((?:\\s?(?:thousand|million|billion|trillion)(?![])|(?:bn|[kKmMB])(?!(?![_])[]))?)(?:\\s?(?:USD|GBP|EUR|VNĐ|VND)(?![]))?"), symbol, text);
  text = sub(r("(?<![])(USD|GBP|EUR|VNĐ|VND)\\s?(\\d{1,3}(?:,\\d{3})+(?:\\.\\d+)?|\\d+(?:\\.\\d+)?)((?:\\s?(?:thousand|million|billion|trillion)(?![])|(?:bn|[kKmMB])(?!(?![_])[]))?)"), (m) => _amount(m[2], m[3], _MONEY[m[1]], false), text);
  text = sub(r("(?<![.,])(\\d{1,3}(?:,\\d{3})+(?:\\.\\d+)?|\\d+(?:\\.\\d+)?)((?:\\s?(?:thousand|million|billion|trillion)(?![])|(?:bn|[kKmMB])(?!(?![_])[]))?)\\s?(₫|€|£|\\$(?!\\d)|đ(?!(?![_])[])|(?:USD|GBP|EUR|VNĐ|VND)(?![]))"), (m) => m[3] !== "đ" ? code(m) : _amount(m[1], m[2], _DONG, false), text);
  return text;
}

function _roman_value(s) {
  let values = [...s].map((c) => ({ I: 1, V: 5, X: 10, L: 50 })[c]);
  return sum([...enumerate(values)].map(([i, v]) => v < Math.max(0, ...values.slice(i + 1)) ? -v : v));
}

function _romans(text) {
  text = sub(r("(?<![])(Chapter|Part|Volume|World War|Section|Act|Phase|Stage|Book|Super Bowl|Type|Level|Grade|Unit) ((?=[IVXL])(?:XL|L?X{0,3})(?:IX|IV|V?I{0,3}))(?!['])"), (m) => m[2] === "I" && match(r(" [a-z]"), m.input.slice((m.index + m[0].length), (m.index + m[0].length) + 2)) ? m[0] : `${m[1]} ${_cardinal(_roman_value(m[2]))}`, text);
  return sub(r("(?<![])(Henry|Louis|Elizabeth|George|Charles|Richard|Edward|James|William|John|Paul|Philip|Benedict|Napoleon) ((?=[IVXL])(?:XL|L?X{0,3})(?:IX|IV|V?I{0,3}))(?!['])"), (m) => has(["I", "L"], m[2]) ? m[0] : `${m[1]} the ${_ordinal(_roman_value(m[2]))}`, text);
}

function _ranges(text) {
  text = sub(r("(\\d)\\s?-\\s?(?=\\d+(?:\\.\\d+)?\\s?=)"), "$1 minus ", text);
  text = sub(r("(?<![A-Za-z\\d.,\\-])((?:\\d{1,3}(?:,\\d{3})+(?:\\.\\d+)?|\\d+(?:\\.\\d+)?)(?:\\s?%|°[CF]?)?)\\s?[–\\-]\\s?(?=[$£€]?\\d)"), "$1 to ", text);
  return sub(r("(\\d)\\s?–\\s?(?=[$£€]?\\d)"), "$1 to ", text);
}

function _fraction(a, b) {
  let name = get(({ "2": "half", "4": "quarter" }), b) || _ordinal(b);
  if (a !== 1) {
    name = b === 2 ? "halves" : name + "s";
  }
  return `${_cardinal(a)} ${name}`;
}

function _fractions(text) {
  text = sub(r("(?<![/])24\\/7(?![/])"), "twenty four seven", text);
  text = sub(r("(?<![/])9\\/11(?![/])"), "nine eleven", text);
  let proper = new Set([2, 3, 4, 5, 6, 8, 16]);
  function speak(m) {
    let words;
    let [whole, a, b] = [m[1], parseInt(m[2], 10), parseInt(m[3], 10)];
    if (0 < a && a < b && has(proper, b)) {
      words = _fraction(a, b);
      if (whole) {
        words = `${_number(whole)} and ` + (a === 1 ? "a " + words.slice(4) : words);
      }
      return words;
    }
    let link = has([5, 10, 100], b) && a <= b ? "out of" : a > 31 || b > 31 ? "over" : "slash";
    return (whole ? `${_number(whole)} ` : "") + `${_number(m[2])} ${link} ${_number(m[3])}`;
  }
  return sub(r("(?<![/.,])(?:(\\d{1,4}) )?(\\d{1,6})\\/(\\d{1,6})(?![/]|[.,]\\d)"), speak, text);
}

function _math(text) {
  text = sub(r("(?<=\\d)\\s?[x×*]\\s?(?=\\d)"), " times ", text);
  text = sub(r("(?<=\\d)[x×](?!(?![_])[])"), " times", text);
  for (let [sign, word] of [["×", "times"], ["÷", "divided by"], ["=", "equals"]]) {
    text = text.replaceAll(sign, ` ${word} `);
  }
  text = sub(r("<="), " at most ", text);
  text = sub(r(">="), " at least ", text);
  text = sub(r("<(?=\\s?[$£€]?\\d)"), " less than ", text);
  text = sub(r(">(?=\\s?[$£€]?\\d)"), " more than ", text);
  text = sub(r("~\\s?(?=[$£€]?\\d)"), " about ", text);
  text = sub(r("(?<=\\d)\\+(?![])(?!\\s?\\d)"), " plus", text);
  text = sub(r("(?<![.)\\-])-(?=[$£€]?\\.?\\d)"), " minus ", text);
  return sub(r("(?<=\\d) - (?=\\d)"), " minus ", text);
}

function _per(text) {
  text = sub(r("(?<=\\d)([kKMB]?(?: ?[A-Za-z]{1,3})?) ?\\/ ?(second|minute|hour|day|night|week|month|year|person|user|kg|km)(?![])"), "$1 per $2", text);
  return sub(r("(?<![])(dollars?|cents?|pounds?|euros?|dong|yen) ?\\/ ?(second|minute|hour|day|night|week|month|year|person|user|kg|km)(?![])"), "$1 per $2", text);
}

function _heights(text) {
  return sub(r("(?<![.,'])([3-8])'\\s?(1[01]|\\d)(?:\"|”|''|(?![']))"), (m) => `${_number(m[1])} foot ${_number(m[2])}`, text);
}

function _units(text) {
  function speak(m) {
    let [number, unit] = [m[1], m[2]];
    return `${_number(number)} ${_UNITS[unit][Number(number !== "1")]}`;
  }
  text = sub(r("(?<![.,])(\\d{1,3}(?:,\\d{3})+(?:\\.\\d+)?|\\d+(?:\\.\\d+)?)\\s?(km\\/h|km\\/s|Mbps|Gbps|kbps|secs|mins|m\\/s|mph|km2|lbs|kHz|MHz|GHz|kWh|mAh|sec|min|hrs|m2|m3|km|cm|mm|kg|mg|lb|oz|ft|ml|mL|°C|°F|KB|MB|GB|TB|Hz|kW|ms|hr|m|g|L|°|%|s|h)(?!(?![_])[]|['/])"), speak, text);
  text = sub(r("(?<![.,])(\\d{1,3}(?:,\\d{3})+(?:\\.\\d+)?|\\d+(?:\\.\\d+)?)\\s?in(?=\\.(?![])|[,;:!?)]|$)"), (m) => `${_number(m[1])} ${m[1] === "1" ? "inch" : "inches"}`, text);
  return sub(r("°\\s?([CF])?(?![])"), (m) => " degrees " + get(({ C: "Celsius", F: "Fahrenheit" }), m[1], ""), text);
}

function _decades(text) {
  text = sub(r("(?<![.,])(1[1-9]\\d0|20\\d0)'?s(?!(?![_])[])"), (m) => _plural(_year(parseInt(m[1], 10))), text);
  text = sub(r("(?<![.,])'?([2-9]0)'?s(?!(?![_])[])"), (m) => _plural(_cardinal(parseInt(m[1], 10))), text);
  text = sub(r("(?<![])(the|mid|early|late|his|her|my|their)([ \\-])'?(10)'?s(?!(?![_])[])"), (m) => `${m[1]}${m[2]}tens`, text);
  return text;
}

function _suffixed(text) {
  text = sub(r("(?<![.,])(\\d{1,3}(?:,\\d{3})+|\\d{1,12})(?:st|nd|rd|th)(?!(?![_])[])", "gi"), (m) => _ordinal(parseInt(m[1].replaceAll(",", ""), 10)), text);
  text = sub(r("(?<![.,])(\\d+(?:\\.\\d+)?)k(?= r(?:un|ace)(?![]))"), (m) => `${_number(m[1])} K`, text);
  text = sub(r("(?<![.,])(\\d{1,3}(?:,\\d{3})+(?:\\.\\d+)?|\\d+(?:\\.\\d+)?)k(?!(?![_])[])"), (m) => `${_number(m[1])} thousand`, text);
  return sub(r("(?<![.,])(\\d{1,3}(?:,\\d{3})+(?:\\.\\d+)?|\\d+(?:\\.\\d+)?)([A-Z])(?!(?![_])[])"), (m) => `${_number(m[1])} ${m[2]}`, text);
}

function _versions(text) {
  text = sub(r("(?<![.])(?:[Vv]ersion )?v(\\d+(?:\\.\\d+)+)(?![]|\\.\\d)"), (m) => "version " + [...[...split(m[1], ".")].map((p) => _number(p))].join(" point "), text);
  return sub(r("(?<![])([CF])#(?![])"), (m) => `${m[1]} sharp`, text);
}

function _codes(text) {
  function speak(m) {
    let caps, short;
    let parts = findall(r("\\d+|(?:(?![\\d_])[])+(?:'(?:(?![\\d_])[])+)?"), m[0]);
    let [out, lettered] = [[], false];
    for (let p of parts) {
      if (isdigit(p)) {
        out.push(lettered ? _paired(p) : _number(p));
        continue;
      }
      lettered = true;
      caps = isascii(p) && isupper(p) && p.length <= 5 && !has(_SAID, p);
      short = isascii(p) && p.length <= 2 && !has(["of", "to", "in", "on", "at", "is", "no"], p.toLowerCase());
      out.push(caps || short ? _spell(p) : p);
    }
    return [...out].join(" ");
  }
  return sub(r("(?<!['])(?=(?:(?![\\d_])[])*\\d|\\d+-?(?![\\d_])[])(?=[\\d\\-]*(?![\\d_])[])(?:(?![_])[])+(?:-(?:(?![_])[])+)*"), speak, sub(r("(?<=(?<![])[A-Z])-(?=\\d)|(?<=[A-Za-z]{2})-(?=\\d)"), "", text));
}

function _plain_numbers(text) {
  text = sub(r("(?<![])(room|flight|suite|bus|route|apartment|apt\\.?) (\\d{3,4})(?![]|[.,]\\d)", "gi"), (m) => `${m[1]} ${_paired(m[2])}`, text);
  if (search(r("(?<![])(?:Python|[Vv]ersion|iOS|Java|PHP|Node|v(?=\\d))"), text)) {
    text = sub(r("(?<![.,$])v?(\\d{1,2})\\.([1-9]\\d)(?![]|[.,]\\d|\\s?%)"), (m) => ` ${_number(m[1])} point ${_number(m[2])}`, text);
  }
  text = sub(r("(?<![.])v?(\\d+(?:\\.\\d+){2,})(?![]|\\.\\d)"), (m) => [...[...split(m[1], ".")].map((p) => _number(p))].join(" point "), text);
  function year(m) {
    let n = parseInt(m[0], 10);
    let before = split(m.input.slice(Math.max(0, m.index - 20), m.index));
    let cue = before.length && has(_YEAR_CUE, strip(before.at(-1), "(\"'").toLowerCase());
    let after = match(r("\\s([a-z]+)"), m.input.slice((m.index + m[0].length), (m.index + m[0].length) + 20));
    if (after && has(_COUNTED, after[1])) {
      return _number(m[0]);
    }
    let dated = search(r("(?:nineteen|twenty|thousand)[a-z ]{0,14} (?:to|and) $"), m.input.slice(Math.max(0, m.index - 40), m.index));
    return cue || dated || n >= 1900 ? _year(n) : _number(m[0]);
  }
  text = sub(r("(?<![.,$])(?:1[1-9]\\d\\d|20\\d\\d)(?![]|[.,]\\d)"), year, text);
  text = sub(r("(?<![.])\\.(?=\\d)"), " point ", text);
  return sub(r("\\d{1,3}(?:,\\d{3})+(?:\\.\\d+)?|\\d+(?:\\.\\d+)?"), (m) => ` ${_number(m[0])} `, text);
}

function _all_capitals(text) {
  if (any([...text].map((c) => islower(c)))) {
    return false;
  }
  let words = [...findall(r("(?:(?![\\d_])[])+"), text)].filter((w) => w.length > 1);
  return words.length >= 3 || any([...words].map((w) => w.length > 5 || has(_EMPHASIS, w)));
}

function _capitals(text) {
  function speak(m) {
    let [word, plural] = [m[1], m[2] || ""];
    if (word === "OK") {
      return "okay" + plural;
    }
    if (word === "JPEG") {
      return "jay peg" + plural;
    }
    if (has(["VND", "USD"], word)) {
      return _MONEY[word][1] + plural;
    }
    if (has(_SAID, word) || has(_EMPHASIS, word)) {
      return m[0];
    }
    return _spell(word) + (plural ? "'s" : "");
  }
  return sub(r("(?<!(?![\\d_])[])([A-Z]{2,5})(s)?(?!(?![\\d_])[])"), speak, text);
}

function _signs(text) {
  text = sub(r("(?<![])and\\/or(?![])", "gi"), "and or", text);
  for (let [sign, word] of [["&", "and"], ["+", "plus"], ["@", "at"], ["%", "percent"], ["$", "dollars"], ["£", "pounds"], ["€", "euros"], ["₫", "dong"], ["¥", "yen"]]) {
    text = text.replaceAll(sign, ` ${word} `);
  }
  text = sub(r("(?<=[])\\/(?=[])"), " slash ", text);
  text = sub(r("[([)\\]]"), ",", text);
  text = sub(r("(?<= )[\\-–]+(?= )|–|--+"), " — ", text);
  text = sub(r("(?<!(?![\\d_])[])-|-(?!(?![\\d_])[])"), " ", text);
  return sub(r("[/#~*<>=°_]"), " ", text);
}

function _tidy(text) {
  text = [...split(text)].join(" ");
  text = sub(r(" (?=[,.?!;:…](?![]))"), "", text);
  text = sub(r(",(?: ?,)+"), ",", text);
  text = sub(r(", ?(?=[.?!;:])"), "", text);
  text = sub(r("([.?!;:]) ?,"), "$1", text);
  return rstrip(lstrip(text, ",;: "), ", ");
}

function _pass(text) {
  text = _clean(text);
  let capitals = _all_capitals(text);
  for (let step of _STEPS) {
    text = step(text);
  }
  if (!capitals) {
    text = _capitals(text);
  }
  text = _tidy(_signs(text));
  return capitals ? text.toUpperCase() : text;
}

function normalize_en(text) {
  let new_;
  for (let _ of range(3)) {
    new_ = _pass(text);
    if (new_ === text) {
      break;
    }
    text = new_;
  }
  return text;
}

const _STEPS = [_dong, _addresses, _abbreviations, _dates, _weekdays, _times, _heights, _phones, _money, _per, _romans, _ranges, _fractions, _math, _decades, _units, _suffixed, _versions, _codes, _plain_numbers];

export { normalize_en };
