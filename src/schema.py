from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


class FormulationModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SetDefinition(FormulationModel):
    name: str
    elements: list[str] = Field(default_factory=list)
    data_source: str | None = None
    data_column: str | None = None


class ParameterValue(FormulationModel):
    indices: list[str]
    value: FiniteFloat


class ParameterDefinition(FormulationModel):
    name: str
    index_sets: list[str] = Field(default_factory=list)
    values: list[ParameterValue] = Field(default_factory=list)
    data_source: str | None = None
    data_columns: list[str] = Field(default_factory=list)


class VariableDefinition(FormulationModel):
    name: str
    index_sets: list[str] = Field(default_factory=list)
    domain: Literal["real", "nonnegative_real", "integer", "nonnegative_integer", "binary"]


class RelationFilter(FormulationModel):
    relation: str
    indices: list[str]


class Constant(FormulationModel):
    type: Literal["constant"] = "constant"
    value: FiniteFloat


class ParameterRef(FormulationModel):
    type: Literal["parameter"] = "parameter"
    name: str
    indices: list[str] = Field(default_factory=list)


class VariableRef(FormulationModel):
    type: Literal["variable"] = "variable"
    name: str
    indices: list[str] = Field(default_factory=list)


class BinaryExpression(FormulationModel):
    type: Literal["binary"] = "binary"
    operator: Literal["+", "-", "*", "/"]
    left: "Expression"
    right: "Expression"


class SumExpression(FormulationModel):
    type: Literal["sum"] = "sum"
    index_set: str
    index: str
    relation_filter: RelationFilter | None = None
    expression: "Expression"


class ComparisonExpression(FormulationModel):
    type: Literal["comparison"] = "comparison"
    operator: Literal["<=", ">=", "=", ">", "<"]
    left: "Expression"
    right: "Expression"


Expression = Annotated[
    Constant | ParameterRef | VariableRef | BinaryExpression | SumExpression | ComparisonExpression,
    Field(discriminator="type"),
]
BinaryExpression.model_rebuild()
SumExpression.model_rebuild()
ComparisonExpression.model_rebuild()


class ObjectiveDefinition(FormulationModel):
    sense: Literal["minimize", "maximize"]
    expression: Expression


class Constraint(FormulationModel):
    name: str
    index_sets: list[str] = Field(default_factory=list)
    indices: list[str] = Field(default_factory=list)
    expression: ComparisonExpression


class DataSource(FormulationModel):
    name: str
    path: str
    format: Literal["csv", "json"]


class RelationDefinition(FormulationModel):
    name: str
    index_sets: list[str]
    data_source: str
    data_columns: list[str]


class OptimizationProblem(FormulationModel):
    name: str
    problem_type: Literal["LP", "MIP", "MILP"]
    sets: list[SetDefinition]
    parameters: list[ParameterDefinition]
    variables: list[VariableDefinition]
    relations: list[RelationDefinition] = Field(default_factory=list)
    data_sources: list[DataSource] = Field(default_factory=list)
    objective: ObjectiveDefinition
    constraints: list[Constraint]
