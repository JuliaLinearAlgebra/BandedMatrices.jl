## Method definitions for generic eltypes - will make copies

# Direct and transposed algorithms

function materialize!(L::Ldiv{<:BandedColumnMajor})
    A, B = L.A, L.B
    checksquare(A)
    ldiv!(factorize(A), B)
end

function copyto!(dest::AbstractVecOrMat, L::Ldiv{<:BandedRowMajor})
    A, B = L.A, L.B
    copyto!(dest, Ldiv(transpose(factorize(transpose(A))), B))
end

function copyto!(dest::AbstractVecOrMat, L::Ldiv{<:ConjLayout{<:BandedRowMajor}})
    A, B = L.A, L.B
    copyto!(dest, Ldiv(factorize(A')', B))
end



# Direct and transposed algorithms
function ldiv!(A::BandedLU{T,<:BandedMatrix}, B::StridedVecOrMat{T}) where {T<:BlasFloat}
    m = size(A.factors,1)
    l,u = bandwidths(A.factors)
    data = bandeddata(A.factors)
    iszero(m) || LAPACK.gbtrs!('N', l, u-l, m, data, A.ipiv, B)
    B
end

function ldiv!(A::BandedLU{T}, B::AbstractVecOrMat{Complex{T}}) where T<:Real
    # c2r = reshape(transpose(reinterpret(T, reshape(B, (1, length(B))))), size(B, 1), 2*size(B, 2))
    a = real.(B)
    b = imag.(B)
    ldiv!(A, a)
    ldiv!(A, b)
    B .= a .+ im.*b
end

function ldiv!(transA::TransposeFact{T,<:BandedLU{T,<:BandedMatrix}}, B::StridedVecOrMat{T}) where {T<:BlasFloat}
    A = transA.parent
    m = size(A.factors,1)
    l,u = bandwidths(A.factors)
    data = bandeddata(A.factors)
    LAPACK.gbtrs!('T', l, u-l, m, data, A.ipiv, B)
end

function ldiv!(transA::TransposeFact{<:Any,<:BandedLU{<:Any,<:BandedMatrix}}, B::AbstractVecOrMat)
    A = transA.parent
    ldiv!(transpose(UnitLowerTriangular(A.factors)), ldiv!(transpose(UpperTriangular(A.factors)), B))
    _apply_inverse_ipiv_rows!(A, B)
end

ldiv!(adjF::AdjointFact{T,<:BandedLU{T,<:BandedMatrix}}, B::AbstractVecOrMat{T}) where {T<:Real} =
    (F = adjF.parent; ldiv!(transpose(F), B))
function ldiv!(adjA::AdjointFact{T,<:BandedLU{T,<:BandedMatrix}}, B::StridedVecOrMat{T}) where {T<:BlasComplex}
    A = adjA.parent
    m = size(A.factors,1)
    l,u = bandwidths(A.factors)
    data = bandeddata(A.factors)
    LAPACK.gbtrs!('C', l, u-l, m, data, A.ipiv, B)
end

function ldiv!(adjA::AdjointFact{<:Any,<:BandedLU{<:Any,<:BandedMatrix}}, B::AbstractVecOrMat)
    error("Implement")
    A = adjA.parent
    ldiv!(adjoint(UnitLowerTriangular(A.factors)), ldiv!(adjoint(UpperTriangular(A.factors)), B))
    _apply_inverse_ipiv!(A, B)
end

\(A::AdjointFact{<:Any,<:BandedLU}, B::Adjoint{<:Any,<:AbstractVecOrMat}) = A \ copy(B)
\(A::TransposeFact{<:Any,<:BandedLU}, B::Transpose{<:Any,<:AbstractVecOrMat}) = A \ copy(B)

# LU uses LAPACK's gbtrf, so other element types are solved by QR
_factorize(::AbstractBandedLayout, _, A) =
    size(A,1) == size(A,2) && float(eltype(A)) <: BlasFloat ? lu(A) : qr(A)

# LinearAlgebra's loops over the bands only, as the other entries add nothing. Matrices whose bands
# cover about half a column (p == 1) or row (p == Inf) or more are left to LinearAlgebra, which is as fast there.
@inline function LinearAlgebra.opnorm(A::BandedMatrix{T,Matrix{T},Base.OneTo{Int}}, p::Real) where {T<:Number}
    m, n = size(A)
    # the same entries are in the bands, and the index arithmetic cannot overflow
    l, u = clamp(bandwidth(A,1), -n, m), clamp(bandwidth(A,2), -m, n)
    if p == 1 && l+u+2 < cld(m,2)
        _opnorm_bands((j,k) -> inbands_getindex(A, k, j), T, n, m, u, l)
    elseif p == Inf && l+u+2 < cld(n,2)
        _opnorm_bands((k,j) -> inbands_getindex(A, k, j), T, m, n, l, u)
    else
        invoke(opnorm, Tuple{AbstractMatrix,Real}, A, p)
    end
end

# maximum over i in 1:n of the sum of norm(entry(i,j)) for j in max(1,i-a):min(len,i+b)
function _opnorm_bands(entry, ::Type{T}, n, len, a, b) where {T}
    Tnorm = typeof(float(real(zero(T))))
    Tsum = promote_type(Float64, Tnorm)
    nrm::Tsum = 0
    for i = 1:n
        s::Tsum = 0
        # max(1,i-a):min(len,i+b), where i-a and i+b could overflow
        for j = (a < i-len ? (1:0) : i-min(a,i-1):i+min(b,len-i))
            s += norm(@inbounds entry(i, j))
        end
        nrm = max(nrm, s)
    end
    convert(Tnorm, nrm)
end
