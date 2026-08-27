import { modelPy, modelPyName, modelPyRole } from "./modelPy";
import { memoryPy, memoryPyName, memoryPyRole } from "./memoryPy";
import { routerPy, routerPyName, routerPyRole, hypernetPy, hypernetPyName, hypernetPyRole } from "./routerHyperPy";
import { mainPy, mainPyName, mainPyRole, requirementsTxt, requirementsName, requirementsRole, readmeMd, readmeName, readmeRole } from "./mainPy";

export interface SourceFile {
  name: string;
  role: string;
  lang: "python" | "text" | "markdown";
  content: string;
}

export const SOURCE_FILES: SourceFile[] = [
  { name: modelPyName, role: modelPyRole, lang: "python", content: modelPy },
  { name: memoryPyName, role: memoryPyRole, lang: "python", content: memoryPy },
  { name: routerPyName, role: routerPyRole, lang: "python", content: routerPy },
  { name: hypernetPyName, role: hypernetPyRole, lang: "python", content: hypernetPy },
  { name: mainPyName, role: mainPyRole, lang: "python", content: mainPy },
  { name: requirementsName, role: requirementsRole, lang: "text", content: requirementsTxt },
  { name: readmeName, role: readmeRole, lang: "markdown", content: readmeMd },
];

export const totalLines = SOURCE_FILES.reduce(
  (acc, f) => acc + f.content.split("\n").length,
  0
);
export const totalBytes = SOURCE_FILES.reduce((acc, f) => acc + f.content.length, 0);
