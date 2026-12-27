const objectId = "[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}";
const uuid = new RegExp(`^${objectId}$`, "i");
const studentPath = new RegExp(`^/students/(${objectId})(/edit)?$`, "i");
const sourcePath = new RegExp(`^/library/(${objectId})(?:/chunks/(${objectId}))?$`, "i");

const sections = {
  "/": { section: "today", view: "today" },
  "/students": { section: "students", view: "list" },
  "/students/new": { section: "students", view: "new" },
  "/library": { section: "library", view: "list" },
  "/library/new": { section: "library", view: "new" },
  "/ai": { section: "ai", view: "ask" },
  "/studio": { section: "studio", view: "members" },
};

export function currentRoute() {
  const [path = "/", query] = (location.hash.slice(1) || "/").split("?", 2);
  const id = new URLSearchParams(query).get("studio");
  const studio = id && uuid.test(id) ? id.toLowerCase() : undefined;
  if (path === "/library/new" && new URLSearchParams(query).get("kind") === "file") {
    return { ...sections[path], file: true };
  }
  if (Object.hasOwn(sections, path)) return sections[path];
  const student = path.match(studentPath);
  if (student) return { section: "students", view: student[2] ? "edit" : "detail", id: student[1].toLowerCase(), studio };
  const source = path.match(sourcePath);
  if (source) return { section: "library", view: "source", id: source[1].toLowerCase(), chunk: source[2]?.toLowerCase(), studio };
  return { section: "missing", view: "missing" };
}

export function go(path, { replace = false } = {}) {
  const hash = `#${path}`;
  if (replace) history.replaceState(null, "", hash);
  else if (location.hash !== hash) location.hash = hash;
}
